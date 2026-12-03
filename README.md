# AI Multi-Agent Travel Planner

**A stateful multi-agent travel planning application built with LangGraph, FastAPI, Groq, and PostgreSQL that orchestrates live flight lookup, real-time hotel search, and structured itinerary generation.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=000)](https://travel-planner-5c33.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C?style=for-the-badge)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Checkpointing-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

**Live App:** [https://travel-planner-5c33.onrender.com](https://travel-planner-5c33.onrender.com)

---

## Problem Statement & Solution

### The Problem
Using a single-prompt LLM chatbot for travel planning breaks down in predictable ways:
- **Stale or hallucinated logistics:** Base LLMs lack access to live flight schedules and current hotel options, often fabricating flight numbers, airports, or outdated listings.
- **Unstructured, monolithic reasoning:** Asking one prompt to parse travel geography, look up logistics, plan a day-by-day schedule, and format a final report produces inconsistent output and makes failures hard to isolate.
- **No persistent execution state:** Stateless chat wrappers discard execution checkpoints across requests.

### The Solution
This project decomposes trip planning into a **deterministic, stateful LangGraph pipeline** backed by specialized tool nodes and PostgreSQL checkpointing. Instead of relying on a single LLM call, user queries flow through dedicated stages for **NLP-to-IATA flight resolution**, **live hotel retrieval**, **budget-aware itinerary synthesis**, and **structured report formatting**—exposed via a FastAPI backend and a responsive web interface with client-side PDF export.

---

## System Architecture & Workflow

The core orchestration is a compiled LangGraph `StateGraph` (`TravelState`) persisted with `PostgresSaver`. Each request executes through four specialized nodes in sequence:

```mermaid
flowchart LR
    U["Web UI / API Client\nPOST /api/travel"] --> API["FastAPI\napp.py"]
    API --> G["LangGraph StateGraph\nPostgresSaver (thread_id)"]

    subgraph Pipeline["Multi-Agent Execution Pipeline"]
        direction LR
        S((START)) --> F["1. flight_agent\nNLP → IATA + AviationStack"]
        F --> H["2. hotel_agent\nTavily Web Search"]
        H --> I["3. itinerary_agent\nGroq LLM Synthesis"]
        I --> R["4. final_agent\n6-Section Report Formatter"]
        R --> E((END))
    end

    G --> S
    E --> DB[("PostgreSQL\nCheckpoint Store")]
    E --> API
```

### Shared Graph State (`TravelState`)
Every node reads from and writes to a strongly typed `TypedDict` state:
- `messages`: Append-only message history (`Annotated[list[AnyMessage], operator.add]`)
- `user_query`: Original natural-language trip request
- `flight_results`: Formatted live flight status/schedule output from AviationStack
- `hotel_results`: Top web search snippets for accommodations from Tavily
- `itinerary`: Drafted day-by-day, budget-aware travel itinerary
- `llm_calls`: Step/invocation counter tracked across the graph run

### Stage-by-Stage Execution
1. **`flight_agent`** — Extracts origin and destination from free-form text (e.g., *"7 days Japan trip from Bangladesh"*), resolves locations to 3-letter IATA codes, and queries the AviationStack API for live flight data.
2. **`hotel_agent`** — Queries the Tavily Search API (`max_results=5`) for destination-specific accommodations and trims snippets to concise 300-character summaries to keep downstream LLM context tight.
3. **`itinerary_agent`** — Invokes Groq (`ChatGroq` with `openai/gpt-oss-20b`) using the retrieved flight and hotel context to build a practical, budget-conscious itinerary.
4. **`final_agent`** — Consolidates all state fields into a consistent 6-section Markdown travel brief (`Trip Summary`, `Flight Information`, `Hotel Suggestions`, `Day-by-Day Itinerary`, `Estimated Budget`, and `Final Recommendations`).

---

## Key Engineering Highlights

- **Custom NLP-to-IATA Resolution Engine:** Parses natural-language route patterns (`from X to Y`, `to Y from X`, direct 3-letter IATA codes, global flight queries, and fallback location extraction) and maps countries, aliases, and cities to primary airports using `airportsdata`, `pycountry`, and a weighted airport-scoring fallback (prioritizing international and capital airports).
- **PostgreSQL State Checkpointing:** Integrates `langgraph-checkpoint-postgres` (`PostgresSaver`) over `psycopg` with automatic `sslmode=require` enforcement for hosted PostgreSQL databases (such as Render) and per-session `thread_id` tracking persisted in browser `localStorage`.
- **Resilient API & Error Handling:** Gracefully handles missing API keys, network timeouts (`timeout=30`), invalid JSON responses, and empty live-flight results—explicitly communicating API limitations (e.g., AviationStack providing live status rather than fare pricing) instead of letting the LLM hallucinate ticket prices.
- **Production-Ready FastAPI Service:** Exposes validated Pydantic endpoints (`POST /api/travel`, `GET /health`, `GET /`) served by Uvicorn and containerized with a slim Python 3.11 `Dockerfile`.
- **Interactive Web Interface:** Renders Markdown responses via `marked.js`, provides one-click copy and formatted A4 PDF export (`html2pdf.js`), quick-prompt presets, and keyboard submission (`Ctrl + Enter`).

---

## Getting Started (`uv`)

### Prerequisites
- Python **3.11+**
- [`uv`](https://docs.astral.sh/uv/) package manager
- API keys for **Groq**, **Tavily**, and **AviationStack**
- A **PostgreSQL** database URL (local or hosted, e.g., Render / Neon / Supabase)

### 1. Clone the Repository
```bash
git clone https://github.com/Nayem-Mursalin/Travel_Planner.git
cd Travel_Planner
```

### 2. Set Up Virtual Environment & Dependencies
```bash
uv venv --python 3.11
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

uv pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
AVIATIONSTACK_API_KEY=your_aviationstack_api_key
DATABASE_URL=postgresql://user:password@host:5432/dbname

# Optional: Default origin airport IATA code when only a destination is specified (defaults to DAC)
DEFAULT_ORIGIN_IATA=DAC
```

> **Note:** If `DATABASE_URL` does not include `sslmode=`, the application automatically appends `sslmode=require`. For local PostgreSQL instances without SSL, explicitly append `?sslmode=disable` to your `DATABASE_URL`.

### 4. Run the Application
```bash
uv run uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser, or verify the API health endpoint at [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health).

### Optional: Run with Docker
```bash
docker build -t travel-planner .
docker run -p 8000:8000 --env-file .env travel-planner
```

---

## Sample Query & Output

### Request (`POST /api/travel`)
```json
{
  "message": "Plan a complete 7 days Japan trip from Bangladesh including flights, hotels and sightseeing under 2 lakhs.",
  "thread_id": null
}
```

### Actual Output
The pipeline resolves `Bangladesh → DAC` and `Japan → NRT`, retrieves flight and hotel context, and returns a structured Markdown travel plan (rendered in the UI and exportable as PDF):

<details>
<summary><strong>Click to expand full sample output (7-Day Japan Adventure)</strong></summary>

#### 7-Day Japan Adventure from Bangladesh – < BDT 200,000
*(All figures are approximate and may vary with season, availability, and exchange rates.)*

##### 1. Trip Summary
- **Departure:** Dhaka (Hazrat Shahjalal International Airport – DAC)
- **Arrival:** Tokyo (Narita International Airport – NRT) or Osaka (Kansai International Airport – KIX) – Narita used for simplicity
- **Duration:** 7 days + 1 night in Japan (6 nights of accommodation)
- **Main Highlights:** Tokyo's neon & culture → Kyoto's temples & bamboo → Osaka's food & nightlife → a day-trip to Nara
- **Budget Ceiling:** BDT 200,000 (~USD 2,400)
- **Key Cost Components:**
  - Flights (BDT 60–90k)
  - Japan Tourist Visa (~BDT 1.2–1.5k)
  - Travel insurance (~BDT 2.5–3k)
  - 7-day JR Pass (~BDT 26k)
  - Hotels (~BDT 38k)
  - Food & misc (~BDT 20k)

##### 2. Flight Information

| Segment | Airline (Recommended) | Typical Route | Approx. Fare (BDT) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Dhaka → Tokyo | Bangladesh Airlines / Qatar Airways / AirAsia X | Dhaka → Doha → Tokyo (or Dhaka → Singapore → Tokyo) | 60,000 – 90,000 | Economy, 12–15h total (incl. 2–3h layover) |
| Tokyo → Dhaka | Same carriers | Tokyo → Dhaka | Same as return | Book a round-trip bundle for a small discount |

> *Tip: Use a multi-city search (Google Flights, Skyscanner). Book 2–3 months in advance or subscribe to flash-sale alerts to capture the lowest fares. If the live flight API cannot pull ticket prices, use the ranges above and double-check on the airline's website.*

##### 3. Hotel Suggestions

| City | Hotel (3-Star / Budget) | Approx. Rate (BDT/night) | Why It Fits the Budget |
| :--- | :--- | :--- | :--- |
| Tokyo | Hotel MyStays Shinjuku (or APA / Toyoko Inn) | 5,000 – 7,000 | Close to Shinjuku Station, free Wi-Fi, breakfast optional |
| Kyoto | Hotel Granvia Kyoto (or a capsule hotel near Kyoto Station) | 6,000 – 8,000 | Direct access to JR lines, good value for short stays |
| Osaka | Hotel Taiyo Osaka (or a business-hotel chain near Umeda) | 5,000 – 7,000 | Near Umeda Station, easy transfer to Nara and Tokyo |

> *Booking tip: Reserve 3–4 weeks ahead via a local travel agent or reputable online portal (e.g., Naria Holidays, Bespoke Travel). Look for free cancellation policies in case of price drops.*

##### 4. Day-by-Day Itinerary

| Day | City | Morning | Afternoon | Evening | Hotel |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Tokyo | Arrive Narita, transfer to hotel via Narita Express (JR) | Check-in, freshen up | Walk to Shibuya Crossing & Hachiko Statue; optional night view at Tokyo Tower | Hotel MyStays Shinjuku |
| 2 | Tokyo | Visit Asakusa & Senso-ji Temple | Explore Akihabara (electronics, anime) | Stroll Ueno Park; free view of Tokyo Skytree | Same hotel |
| 3 | Tokyo → Kyoto | Shinkansen to Kyoto (JR Pass) | Check-in, then Fushimi Inari Taisha (red torii) | Walk through Gion (possible geisha sighting) | Hotel Granvia Kyoto |
| 4 | Kyoto | Bamboo Grove, Arashiyama | Kinkaku-ji (Golden Pavilion) | Philosopher's Path walk (free) | Same hotel |
| 5 | Kyoto → Nara → Osaka | Day-trip to Nara (Todai-ji, Nara Park) | Return to Kyoto, then train to Osaka (JR Pass) | Dotonbori neon & street food | Hotel Taiyo Osaka |
| 6 | Osaka | Osaka Castle & park | Kuromon Ichiba Market (snacks) | Umeda Sky Building (free observation deck) | Same hotel |
| 7 | Osaka → Tokyo → Dhaka | Morning train back to Tokyo (JR Pass) | Souvenir shopping (Ameya-Yokocho) | Late-night flight back to Dhaka | — |

*Transport: A 7-day JR Pass covers inter-city trains (Tokyo–Kyoto–Osaka) and local JR lines. A Regional Pass (e.g., JR West) is also an option for a smaller budget, though the national pass offers more flexibility.*

##### 5. Estimated Budget (Per Person)

| Category | Approx. Cost (BDT) | Notes |
| :--- | :--- | :--- |
| Flights | 60,000 – 90,000 | Economy, 2-stop |
| Visa | 1,200 – 1,500 | 90-day tourist visa |
| Travel Insurance | 2,500 – 3,000 | 3-day policy |
| JR Pass (7-day) | 26,000 | National Pass (covers Tokyo–Kyoto–Osaka) |
| Hotels | 38,000 | 6 nights (average 6,333/night) |
| Food | 14,000 | 2,000 BDT/day |
| SIM / e-SIM | 2,000 | 7-day data plan |
| Miscellaneous (entrance fees, souvenirs, buffer) | 10,000 | — |

</details>

---

## Future Roadmap

- **Parallel Tool Execution:** Run `flight_agent` and `hotel_agent` concurrently via LangGraph fan-out/fan-in branches to cut end-to-end latency.
- **Live Fare Pricing Integration:** Integrate a flight-pricing API (e.g., Amadeus) alongside AviationStack to return real-time ticket fares and multi-leg pricing.
- **True Multi-Turn Conversational Memory:** Pass prior checkpointed `messages` into the synthesis prompts so users can iteratively refine itineraries (e.g., *"Swap Day 4 to Nikko"* or *"Lower hotel budget"*).
- **Streaming Responses (SSE):** Stream intermediate agent progress and token output to the frontend so users see live stage updates instead of waiting for full graph completion.
- **Connection Pooling & Async DB Driver:** Replace the single synchronous `psycopg.connect` instance with `AsyncPostgresSaver` and `psycopg_pool` for higher concurrency under production load.
- **Automated Test Suite:** Add unit tests for IATA route parsing (`tools/flight_tool.py`) and integration tests with mocked external APIs.

---

## License

This project is licensed under the [MIT License](LICENSE).
