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
  "message": "Plan a budget-friendly 2-day Dubai trip from Dhaka with flights, hotels, and sightseeing.",
  "thread_id": null
}
```

### Actual Output
The pipeline resolves `Dhaka → DAC` and `Dubai → DXB`, retrieves flight and hotel context, and returns a structured 6-section Markdown report (rendered in the UI and exportable as PDF):

<details>
<summary><strong>Click to expand full sample output (Dubai 2-Day Escape)</strong></summary>

#### Dubai 2-Day Escape – From Dhaka (Bangladesh) to Dubai (UAE)

**Total estimated cost per person:** ~36,000 BDT (~$450 USD)
- Flights (round-trip): ~20,000 BDT
- 2-night stay: ~6,000 BDT
- UAE e-Visa: ~7,000 BDT
- Food, transport & misc: ~3,000 BDT

> *Tip: Book flights and hotels 2–3 months in advance. Mid-week (Tue–Thu) departures usually offer 10–15% lower fares.*

##### 1. Trip Summary
- **Departure city:** Dhaka (DAC)
- **Destination:** Dubai (DXB)
- **Duration:** 3 days (2 full days in Dubai, 1 day travel)
- **Main attractions:** Burj Khalifa, Dubai Mall & Fountain, Desert Safari, Dubai Creek, Gold & Spice Souks, optional Palm Jumeirah
- **Travel style:** Budget-friendly with a mix of paid attractions and free experiences

##### 2. Flight Information
*Live flight APIs (e.g., AviationStack) provide status and schedules but not ticket prices. For fare quotes, use a flight-pricing API such as Amadeus or book directly on the airline's website.*

| Airline | Flight (One-Way) | Departure (Dhaka) | Arrival (Dubai) | Duration | Approx. Ticket Price (BDT) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Emirates | EK 131 (direct) | 18:30 | 21:30 | 4h 30m | 12,000 |
| Air Arabia | GZ 226 (direct) | 07:45 | 10:45 | 4h | 9,000 |
| flydubai | FDB 179 (direct) | 23:45 | 02:45 (+1 day) | 4h | 8,500 |

- **Recommended choice:** Air Arabia (lowest fare, comfortable schedule) or Emirates (higher comfort, better baggage allowance).
- **Booking:** Use the airline's official website or a reputable OTA (Skyscanner, Kayak). Always double-check baggage limits if traveling light.

##### 3. Hotel Suggestions

| Hotel | Location | Room Type | 2-Night Rate (BDT) | Key Amenities | Booking Link |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Rove Downtown | Near Dubai Mall & Burj Khalifa | 1-bedroom studio | ~6,000 | Free Wi-Fi, 24-h gym, rooftop pool, metro shuttle | [Rove Downtown](https://www.rovhotels.com/dubai/rove-downtown) |
| Citymax Hotel Al Barsha | Near Mall of the Emirates | 1-bedroom | ~5,000 | Free Wi-Fi, breakfast, rooftop pool | [Citymax Al Barsha](https://www.citymaxhotels.com/albarsha) |
| Premier Inn Dubai Al Jaddaf | Near Al Jaddaf Waterfront | 1-bedroom | ~4,500 | Free breakfast, 24-h front desk | [Premier Inn Al Jaddaf](https://www.premierinn.com/dubai/aljaddaf) |

- **Why Rove Downtown?** 2-minute walk to Burj Khalifa & Dubai Mall, budget-friendly, rooftop pool, and close to the Red Line metro.
- **Check-in / Check-out:** 14:00 / 12:00 (late check-out available for an extra fee).

##### 4. Day-by-Day Itinerary

**Day 1 – Arrival & Iconic Dubai**

| Time | Activity | Notes |
| :--- | :--- | :--- |
| 07:45 – 10:45 | Fly from Dhaka to Dubai (Air Arabia GZ 226) | Arrive at 10:45 Dubai time |
| 11:15 – 12:00 | Transfer to hotel | Taxi or metro |
| 12:30 – 14:30 | Lunch & check-in | Try a local café in Bur Dubai |
| 15:00 – 17:30 | Burj Khalifa – "At The Top" 124th/125th floor | Book tickets online 2–3 days ahead (~$200) |
| 17:45 – 18:30 | Walk through Dubai Mall (art gallery, ice rink) | Free entry |
| 19:00 – 20:30 | Dubai Fountain show | Best at 7 pm – 8 pm |
| 21:00 – 23:00 | Dhow Dinner Cruise (Al Seef) | Approx. $150 per person (includes dinner) |

**Day 2 – Culture & Adventure**

| Time | Activity | Notes |
| :--- | :--- | :--- |
| 08:00 – 10:00 | Desert Safari (morning) | Includes dune bashing, camel ride, breakfast & short cultural show (~$150) |
| 10:30 – 13:00 | Free time – relax at hotel or stroll in Al Seef promenade | — |
| 13:30 – 15:30 | Dubai Creek – Old Dubai, Gold & Spice Souks | Take an abra (water taxi) – $1 per ride |
| 16:00 – 18:00 | Palm Jumeirah – optional Aquaventure or Atlantis lobby | Quick photo-op at Atlantis lobby (free) |
| 19:00 – 20:30 | Dinner (local or Bangladeshi spot) | Try "Al Safat" (Bangladeshi) in Karama |
| 21:00 – 23:00 | Return to hotel & relax | — |

**Day 3 – Return to Dhaka**

| Time | Activity | Notes |
| :--- | :--- | :--- |
| 06:00 – 09:00 | Early breakfast | — |
| 09:30 – 12:30 | Transfer to Dubai Airport | — |
| 13:30 – 16:30 | Fly back to Dhaka (Emirates EK 130) | Arrive 16:30 Dhaka time |

##### 5. Estimated Budget (Per Person)

| Item | Cost (BDT) | Notes |
| :--- | :--- | :--- |
| Round-trip flight | 20,000 | Approx. based on Air Arabia fares |
| 2-night hotel (Rove Downtown) | 6,000 | Inclusive of taxes |
| UAE e-Visa | 7,000 | 30-day visa, online application |
| Food & drinks | 3,000 | Rough estimate for meals & snacks |
| Transport (metro, taxis, abra) | 1,000 | — |
| Attractions (Burj Khalifa, Desert Safari, Dhow cruise) | 6,000 | — |
| **Total** | **~33,000 BDT** | **~$415 USD** |

*The budget above is a rough guide. Prices fluctuate with season, booking time, and exchange rates.*

##### 6. Final Recommendations
- **Book Early:** Secure flights and hotels 2–3 months ahead; mid-week departures are cheaper.
- **Use a Travel App:** Google Flights or Skyscanner for fare alerts; Booking.com or Agoda for hotel deals.
- **Pack Light:** Dubai's climate is hot; a carry-on is enough for a 2-day trip.
- **Currency:** Bring a small amount of cash (AED) for taxis and small vendors; most places accept cards.
- **Visa:** Apply online through the UAE e-Visa portal (3–5 business days processing).
- **Connectivity:** Buy a local SIM (e.g., Etisalat, Du) for data and local calls.
- **Health & Safety:** Stay hydrated, wear sunscreen, and keep travel insurance handy.
- **Cultural Etiquette:** Dress modestly in mosques and traditional markets; respect local customs.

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
