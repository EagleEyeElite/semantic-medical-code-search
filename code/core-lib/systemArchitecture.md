# Semsearch System Architecture

The same graph in two layouts. They are identical apart from the `flowchart`
direction — edit both, or neither. Horizontal reads better on a wide screen;
vertical fits a narrow column and prints better.

## Horizontal

```mermaid
%%{init: {'theme': 'default', 'themeVariables': {'fontSize': '20px'}}}%%
flowchart LR
    FHIR[("FHIR Packages")]

    subgraph IndexBuilder["lucene-index-builder"]
        direction TB
        Processor["Load FHIR packages<br/>→ Extract CodeSystems<br/>→ Generate embeddings<br/>→ Build index"]
        CoreLib1["core-lib<br/>(Embedding & Index Building)"]
        Processor -.- CoreLib1
    end

    Q1["User<br/>Search Request"]

    LuceneDB[("Lucene Index")]

    subgraph Backend["search-service"]
        API["GET /semantic-search"]
        CoreLib3["core-lib<br/>(Index Querying)"]
        API -.- CoreLib3
    end

    subgraph Embed["embed-service"]
        EmbedAPI["GET /embed"]
        CoreLib2["core-lib<br/>(Embedding)"]
        EmbedAPI -.- CoreLib2
    end

    subgraph Rerank["rerank-service"]
        RerankAPI["GET /rerank"]
    end

    subgraph ModelTrainer["model-trainer"]
        TrainerModule["Model Training<br/>& Fine-tuning"]
    end

    subgraph ModelRegistry["model-registry"]
        RegistryModule["Model Storage<br/>& Versioning"]
    end

    FHIR --> IndexBuilder

    %% Main workflow - Index building
    IndexBuilder -->|"1. Build index"| LuceneDB

    %% Query-time interactions
    Q1 -->|"2a. Search request"| Backend
    LuceneDB -->|"2c. KNN search results"| Backend
    Backend -->|"2b. Request query vector"| Embed
    Backend -->|"2d. Rerank results"| Rerank

    %% Styling
    classDef inputStyle fill:#e1f5ff,stroke:#01579b,stroke-width:2px
    classDef processStyle fill:#fff3e0,stroke:#e65100,stroke-width:2px
    classDef storageStyle fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    classDef serviceStyle fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px
    classDef userStyle fill:#fff9c4,stroke:#f57f17,stroke-width:2px
    classDef coreLibStyle fill:#f0f0f0,stroke:#666666,stroke-width:2px,stroke-dasharray: 5 5


    class FHIR,LuceneDB inputStyle
    class Processor,TrainerModule,RegistryModule processStyle
    class API,EmbedAPI,RerankAPI serviceStyle
    class Q1 userStyle
    class CoreLib1,CoreLib2,CoreLib3 coreLibStyle
   
```

## Vertical

```mermaid
%%{init: {'theme': 'default', 'themeVariables': {'fontSize': '20px'}}}%%
flowchart TB
    FHIR[("FHIR Packages")]

    subgraph IndexBuilder["lucene-index-builder"]
        direction TB
        Processor["Load FHIR packages<br/>→ Extract CodeSystems<br/>→ Generate embeddings<br/>→ Build index"]
        CoreLib1["core-lib<br/>(Embedding & Index Building)"]
        Processor -.- CoreLib1
    end

    Q1["User<br/>Search Request"]

    LuceneDB[("Lucene Index")]

    subgraph Backend["search-service"]
        API["GET /semantic-search"]
        CoreLib3["core-lib<br/>(Index Querying)"]
        API -.- CoreLib3
    end

    subgraph Embed["embed-service"]
        EmbedAPI["GET /embed"]
        CoreLib2["core-lib<br/>(Embedding)"]
        EmbedAPI -.- CoreLib2
    end

    subgraph Rerank["rerank-service"]
        RerankAPI["GET /rerank"]
    end

    subgraph ModelTrainer["model-trainer"]
        TrainerModule["Model Training<br/>& Fine-tuning"]
    end

    subgraph ModelRegistry["model-registry"]
        RegistryModule["Model Storage<br/>& Versioning"]
    end

    FHIR --> IndexBuilder

    %% Main workflow - Index building
    IndexBuilder -->|"1. Build index"| LuceneDB

    %% Query-time interactions
    Q1 -->|"2a. Search request"| Backend
    LuceneDB -->|"2c. KNN search results"| Backend
    Backend -->|"2b. Request query vector"| Embed
    Backend -->|"2d. Rerank results"| Rerank

    %% Styling
    classDef inputStyle fill:#e1f5ff,stroke:#01579b,stroke-width:2px
    classDef processStyle fill:#fff3e0,stroke:#e65100,stroke-width:2px
    classDef storageStyle fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    classDef serviceStyle fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px
    classDef userStyle fill:#fff9c4,stroke:#f57f17,stroke-width:2px
    classDef coreLibStyle fill:#f0f0f0,stroke:#666666,stroke-width:2px,stroke-dasharray: 5 5


    class FHIR,LuceneDB inputStyle
    class Processor,TrainerModule,RegistryModule processStyle
    class API,EmbedAPI,RerankAPI serviceStyle
    class Q1 userStyle
    class CoreLib1,CoreLib2,CoreLib3 coreLibStyle
   
```
