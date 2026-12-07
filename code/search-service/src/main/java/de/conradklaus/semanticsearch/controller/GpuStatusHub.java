package de.conradklaus.semanticsearch.controller;

import java.io.IOException;
import java.time.Instant;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CopyOnWriteArraySet;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.Consumer;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Component;
import org.springframework.web.socket.CloseStatus;
import org.springframework.web.socket.TextMessage;
import org.springframework.web.socket.WebSocketSession;

/**
 * The GPU job's status, pushed by the job and fanned out to whoever watches.
 *
 * <p>The job (rerank-service) connects OUT to {@code /ws/gpu/push} and sends a frame whenever it
 * has one: every change of its startup, every change of a model or a card, twice a second while a
 * model loads, every few seconds otherwise. Nobody polls it. This hub keeps the latest frame and
 * sends every frame to every consumer holding {@code /ws/gpu} (the frontend's relay, on behalf of
 * the browsers); a consumer that connects gets the latest frame first, so a page opened mid-load
 * sees where the load is at once.
 */
@Slf4j
@Component
public class GpuStatusHub {
  private final Set<WebSocketSession> consumers = new CopyOnWriteArraySet<>();
  /** Told of every frame, in this thread: the retriever registry rebuilds its catalog from it. */
  private final Set<Consumer<String>> listeners = new CopyOnWriteArraySet<>();
  /** Told when the job's push socket closes: the registry marks the vector stages unknown. */
  private final Set<Runnable> goneListeners = new CopyOnWriteArraySet<>();
  private volatile String latest;
  private volatile Instant receivedAt;
  /** The socket the frames come in on; a new job's socket replaces an old one's. */
  private volatile WebSocketSession producer;

  /**
   * The consumers are written to from HERE, never from the producer's thread. int, 2026-09-16:
   * a frame was fanned out to every consumer with a blocking send on the thread that had just
   * read it from the job, and one consumer was the previous frontend pod's socket, replaced by
   * a deploy without a close. Each send to it blocked for Tomcat's twenty-second send timeout
   * before the consumer was dropped, and while it did, nothing the job sent was read: its whole
   * load, and its "serving", arrived as a one-second burst 2-3 s after the proxy had the job
   * serving, and the catalog said "the GPU job is loading" for a job that was not. The
   * listeners (the catalog) are told synchronously, before any consumer is written to; the
   * consumers get the frame from this thread, and a dead one costs the others three seconds
   * (BLOCKING_SEND_TIMEOUT below), not the catalog anything.
   */
  private final ExecutorService fanout =
      Executors.newSingleThreadExecutor(
          r -> {
            Thread t = new Thread(r, "gpu-status-fanout");
            t.setDaemon(true);
            return t;
          });

  /** How long one write to one consumer may block before the consumer is dropped. */
  static final long CONSUMER_SEND_TIMEOUT_MS = 3_000;

  /** What the job last said, or null before it said anything. */
  public Map<String, Object> latest() {
    String frame = latest;
    if (frame == null) return null;
    return Map.of("received_at", receivedAt.toString(), "frame", frame);
  }

  public String latestFrame() {
    return latest;
  }

  public Instant receivedAt() {
    return receivedAt;
  }

  public void addListener(Consumer<String> listener) {
    listeners.add(listener);
  }

  public void addGoneListener(Runnable listener) {
    goneListeners.add(listener);
  }

  /** Whether a job is holding the push socket right now. */
  public boolean producerConnected() {
    return producer != null;
  }

  public void producerConnected(WebSocketSession session) {
    WebSocketSession old = producer;
    producer = session;
    session.getAttributes().put("org.apache.tomcat.websocket.BLOCKING_SEND_TIMEOUT", CONSUMER_SEND_TIMEOUT_MS);
    if (old != null && old != session) {
      // The job that was replaced keeps its socket until its process dies, and the router
      // reports that 7-28 s later (int, 2026-09-16). Until it did, nothing the NEW job sent was
      // processed -- its whole load and its "serving" arrived as a one-second burst the moment
      // the old close came through (the catalog transition log, three restarts in a row, with
      // the fan-out already off the producer's thread). Whatever serialises the two inside the
      // container, the stale socket is what the new one waits on, so it is closed here, now,
      // from the fan-out thread (a close frame to a dead peer may itself block). Its close
      // callback then finds it is not the producer any more and changes nothing.
      log.info("GPU job pushing status: a new socket replaces the previous one, which is closed");
      fanout.execute(
          () -> {
            try {
              if (old.isOpen()) old.close(CloseStatus.NORMAL);
            } catch (IOException | IllegalStateException ignored) {
              // already gone
            }
          });
    }
  }

  /**
   * The push socket closed. If it was the CURRENT producer's (a job that was replaced keeps its
   * socket until the process dies, which may be after its successor connected), the last frame
   * stops being the truth at once: the listeners are told, and every consumer gets one message
   * saying so, so a page does not keep showing "ready" for a job that is gone. Nothing is
   * invented about what the job is doing now -- the message says only that it stopped reporting.
   */
  public void producerClosed(WebSocketSession session) {
    if (producer != session) return;
    producer = null;
    latest = null;
    receivedAt = null;
    for (Runnable listener : goneListeners) {
      try {
        listener.run();
      } catch (RuntimeException e) {
        log.warn("a GPU status listener failed on the job going: {}", e.toString());
      }
    }
    TextMessage message =
        new TextMessage(
            "{\"producer\":\"gone\",\"detail\":\"the GPU job's status stream closed\",\"at\":\""
                + Instant.now()
                + "\"}");
    fanout.execute(() -> {
      for (WebSocketSession consumer : consumers) {
        send(consumer, message);
      }
    });
  }

  /** A frame from the job: kept, told to the listeners, and sent on to every consumer at once. */
  public void publish(String frame) {
    latest = frame;
    receivedAt = Instant.now();
    for (Consumer<String> listener : listeners) {
      try {
        listener.accept(frame);
      } catch (RuntimeException e) {
        log.warn("a GPU status listener failed on a frame: {}", e.toString());
      }
    }
    TextMessage message = new TextMessage(frame);
    fanout.execute(() -> {
      for (WebSocketSession consumer : consumers) {
        send(consumer, message);
      }
    });
  }

  public void addConsumer(WebSocketSession session) {
    // A write to this consumer blocks the fan-out for at most this long; Tomcat's default is
    // twenty seconds, per frame, for as long as a dead peer takes to be noticed.
    session.getAttributes().put("org.apache.tomcat.websocket.BLOCKING_SEND_TIMEOUT", CONSUMER_SEND_TIMEOUT_MS);
    try {
      Object nativeSession =
          session instanceof org.springframework.web.socket.adapter.standard.StandardWebSocketSession std
              ? std.getNativeSession()
              : null;
      if (nativeSession instanceof jakarta.websocket.Session js) {
        js.getUserProperties().put("org.apache.tomcat.websocket.BLOCKING_SEND_TIMEOUT", CONSUMER_SEND_TIMEOUT_MS);
      }
    } catch (RuntimeException ignored) {
      // a session of another kind (tests); the default timeout applies
    }
    consumers.add(session);
    String frame = latest;
    if (frame != null) fanout.execute(() -> send(session, new TextMessage(frame)));
  }

  /** Wait for everything queued for the consumers to be written. For tests. */
  void drain() throws InterruptedException {
    java.util.concurrent.CountDownLatch done = new java.util.concurrent.CountDownLatch(1);
    fanout.execute(done::countDown);
    done.await(5, java.util.concurrent.TimeUnit.SECONDS);
  }

  public void removeConsumer(WebSocketSession session) {
    consumers.remove(session);
  }

  public int consumerCount() {
    return consumers.size();
  }

  private void send(WebSocketSession session, TextMessage message) {
    try {
      synchronized (session) {
        if (session.isOpen()) session.sendMessage(message);
      }
    } catch (IOException | IllegalStateException e) {
      // A consumer that cannot take a frame is gone: drop it, the next one repairs it.
      consumers.remove(session);
      try {
        session.close(CloseStatus.GOING_AWAY);
      } catch (IOException ignored) {
        // already closed
      }
    }
  }
}
