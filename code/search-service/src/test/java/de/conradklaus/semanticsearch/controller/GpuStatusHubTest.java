package de.conradklaus.semanticsearch.controller;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

import java.io.IOException;
import java.net.URI;
import org.junit.jupiter.api.Test;
import org.springframework.web.socket.CloseStatus;
import org.springframework.web.socket.TextMessage;
import org.springframework.web.socket.WebSocketSession;

/**
 * The GPU job's status is PUSHED: a frame the job sends reaches every consumer at once, a consumer
 * that arrives late gets the latest frame, and a producer without the token is closed on the spot.
 */
class GpuStatusHubTest {

  @Test
  void aFrameReachesEveryConsumerAndALateOneGetsTheLatest() throws Exception {
    GpuStatusHub hub = new GpuStatusHub();
    WebSocketSession a = openSession();
    WebSocketSession b = openSession();
    hub.addConsumer(a);
    hub.drain();
    hub.addConsumer(b);
    hub.drain();
    verify(a, never()).sendMessage(any()); // nothing pushed yet: nothing to say

    hub.publish("{\"readiness\":{\"progress\":{\"done_bytes\":9}}}");

    hub.drain();
    verify(a).sendMessage(new TextMessage("{\"readiness\":{\"progress\":{\"done_bytes\":9}}}"));
    verify(b).sendMessage(new TextMessage("{\"readiness\":{\"progress\":{\"done_bytes\":9}}}"));

    WebSocketSession late = openSession();
    hub.addConsumer(late);
    hub.drain();
    verify(late).sendMessage(new TextMessage("{\"readiness\":{\"progress\":{\"done_bytes\":9}}}"));
    assertEquals("{\"readiness\":{\"progress\":{\"done_bytes\":9}}}", hub.latest().get("frame"));
    assertEquals(3, hub.consumerCount());
  }

  @Test
  void theProducerGoingDropsTheLastFrameAndTellsEveryone() throws Exception {
    GpuStatusHub hub = new GpuStatusHub();
    WebSocketSession consumer = openSession();
    hub.addConsumer(consumer);
    hub.drain();
    int[] gone = {0};
    hub.addGoneListener(() -> gone[0]++);

    WebSocketSession job = openSession();
    hub.producerConnected(job);
    hub.publish("{\"readiness\":{\"status\":\"ready\"}}");
    hub.drain();
    assertTrue(hub.producerConnected());

    // A socket that is not the current producer's (an older job's, closing
    // after its successor connected) changes nothing.
    hub.producerClosed(openSession());
    assertEquals(0, gone[0]);
    assertNotNull(hub.latest());

    hub.producerClosed(job);
    hub.drain();
    assertEquals(1, gone[0]);
    assertNull(hub.latest(), "the last frame was that job's; it is not carried forward");
    assertFalse(hub.producerConnected());
    verify(consumer)
        .sendMessage(
            org.mockito.ArgumentMatchers.argThat(
                (org.springframework.web.socket.WebSocketMessage<?> m) ->
                    String.valueOf(m.getPayload()).contains("\"producer\":\"gone\"")));

    // A late consumer gets nothing: there is no frame to give it.
    WebSocketSession late = openSession();
    hub.addConsumer(late);
    hub.drain();
    verify(late, never()).sendMessage(any());
  }

  @Test
  void aConsumerThatCannotTakeAFrameIsDropped() throws Exception {
    GpuStatusHub hub = new GpuStatusHub();
    WebSocketSession gone = openSession();
    doThrow(new IOException("broken pipe")).when(gone).sendMessage(any());
    hub.addConsumer(gone);
    hub.drain();
    hub.publish("{}");
    hub.drain();
    assertEquals(0, hub.consumerCount());
    verify(gone).close(CloseStatus.GOING_AWAY);
  }

  @Test
  void aDeadConsumerDoesNotHoldUpTheCatalog() throws Exception {
    // int, 2026-09-16: the previous frontend pod's socket, replaced by a deploy without a
    // close, blocked every send for Tomcat's twenty-second timeout on the producer's own
    // thread, and the catalog followed the job's frames a burst at a time. The listener (the
    // catalog) hears the frame before any consumer is written to, and a consumer that hangs
    // costs the producer's thread nothing.
    GpuStatusHub hub = new GpuStatusHub();
    java.util.List<String> heard = new java.util.ArrayList<>();
    hub.addListener(heard::add);
    WebSocketSession stuck = mock(WebSocketSession.class);
    when(stuck.isOpen()).thenReturn(true);
    when(stuck.getAttributes()).thenReturn(new java.util.HashMap<>());
    java.util.concurrent.CountDownLatch release = new java.util.concurrent.CountDownLatch(1);
    doAnswer(inv -> { release.await(5, java.util.concurrent.TimeUnit.SECONDS); return null; })
        .when(stuck).sendMessage(any());
    hub.addConsumer(stuck);
    long t0 = System.nanoTime();
    hub.publish("{\"readiness\":{\"progress\":{\"done_bytes\":1}}}");
    hub.publish("{\"readiness\":{\"progress\":{\"done_bytes\":2}}}");
    long ms = (System.nanoTime() - t0) / 1_000_000;
    assertTrue(ms < 1000, "publish returned in " + ms + " ms with a consumer hung");
    assertEquals(2, heard.size(), "the listener heard both frames at once");
    assertEquals("{\"readiness\":{\"progress\":{\"done_bytes\":2}}}", hub.latestFrame());
    release.countDown();
    hub.drain();
  }

  @Test
  void aProducerWithoutTheTokenIsRefused() throws Exception {
    GpuStatusHub hub = new GpuStatusHub();
    GpuStatusSockets sockets = new GpuStatusSockets(hub, "s3cret", "*");
    assertTrue(sockets.accepts(URI.create("wss://x/ws/gpu/push?token=s3cret")));
    assertFalse(sockets.accepts(URI.create("wss://x/ws/gpu/push?token=wrong")));
    assertFalse(sockets.accepts(URI.create("wss://x/ws/gpu/push")));
    // No token configured: nobody may push, whatever they send.
    assertFalse(new GpuStatusSockets(hub, "", "*").accepts(URI.create("wss://x/ws/gpu/push?token=")));

    WebSocketSession intruder = openSession();
    when(intruder.getUri()).thenReturn(URI.create("wss://x/ws/gpu/push?token=wrong"));
    sockets.new ProducerHandler().afterConnectionEstablished(intruder);
    verify(intruder).close(CloseStatus.POLICY_VIOLATION);
    sockets.new ProducerHandler().handleTextMessage(intruder, new TextMessage("{\"spoofed\":1}"));
    assertNull(hub.latest());
  }

  private static WebSocketSession openSession() {
    WebSocketSession session = mock(WebSocketSession.class);
    when(session.isOpen()).thenReturn(true);
    return session;
  }
}
