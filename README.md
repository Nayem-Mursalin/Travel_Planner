# AI Multi-Agent Travel Planner (MCP + LangGraph)

**A stateful multi-agent travel planning application built with LangGraph, Model Context Protocol (MCP), FastAPI, Groq, and PostgreSQL that orchestrates flight guidance, real-time hotel search, weather forecasts, and structured itinerary generation.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=000)](https://travel-planner-5c33.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C?style=for-the-badge)](https://github.com/langchain-ai/langgraph)
[![MCP](https://img.shields.io/badge/MCP-Multi--Server-6E56CF?style=for-the-badge)](https://modelcontextprotocol.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Checkpointing-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

**Live App:** [https://travel-planner-5c33.onrender.com](https://travel-planner-5c33.onrender.com)

---

## Problem Statement & Solution

### The Problem
Using a single-prompt LLM chatbot for travel planning breaks down in predictable ways:
- **Stale or hallucinated logistics:** Base LLMs lack access to live aviation data, current hotel listings, and real-time weather forecasts, often fabricating outdated or inaccurate travel details.
- **Tightly coupled tool integrations:** Hardcoding custom wrappers for every third-party API makes multi-tool agents brittle and difficult to extend.
- **Unstructured, monolithic reasoning:** Asking one prompt to gather logistics, check weather, plan a day-by-day schedule, and format a final report produces inconsistent output and makes failures hard to isolate.
- **No persistent execution state:** Stateless chat wrappers discard execution checkpoints across requests.

### The Solution
This project decomposes trip planning into a **deterministic, stateful 5-node LangGraph pipeline** connected to external data sources through the **Model Context Protocol (MCP)** and persisted with **PostgreSQL checkpointing**. User queries flow through dedicated stages for **aviation MCP guidance**, **Tavily MCP hotel retrieval**, **custom FastMCP weather forecasting**, **budget-aware itinerary synthesis**, and **structured report formatting**—exposed via a FastAPI backend and a responsive web interface with client-side PDF export.

---

## System Architecture & Workflow

The system runs **5 specialized agents sequentially** inside a LangGraph `StateGraph` (`TravelState`). External data is fetched through three **MCP servers** via `MultiServerMCPClient`, and graph state is checkpointed in **PostgreSQL** (`PostgresSaver`) per `thread_id`:

```mermaid
flowchart LR
    U([User]) --> API[FastAPI]
    API --> F[Flight Agent]
    F --> H[Hotel Agent]
    H --> W[Weather Agent]
    W --> I[Itinerary Agent]
    I --> R[Final Agent]
    R --> O([Travel Plan])

    F -.- M1[AviationStack MCP]
    H -.- M2[Tavily MCP]
    W -.- M3[Weather FastMCP]
    R -.- DB[(PostgreSQL)]
```

### Agents & Responsibilities

| Stage | Node | Role & Data Source |
| :--- | :--- | :--- |
| 1 | `flight_agent` | Fetches airport and airline reference data concurrently from **AviationStack MCP** (`list_airports`, `list_airlines` via `asyncio.gather`) and synthesizes concise flight guidance with Groq (`openai/gpt-oss-20b`). |
| 2 | `hotel_agent` | Queries the remote **Tavily MCP** server (`tavily_search`, `max_results=3`) for destination accommodations and formats/truncates snippets (`≤1,800` chars). |
| 3 | `weather_agent` | Extracts the destination's primary city, then concurrently fetches current weather and a 5-step forecast from the custom **Weather FastMCP** server (`OpenWeatherMap`). |
| 4 | `itinerary_agent` | Combines capped flight, hotel, and weather context into a practical, budget-aware, day-by-day itinerary via Groq. |
| 5 | `final_agent` | Consolidates all state fields into a structured 6-section Markdown report (`Trip Summary`, `Flight Information`, `Hotel Suggestions`, `Day-by-Day Itinerary`, `Estimated Budget`, and weather-aware `Final Recommendations`). |

### Shared Graph State (`TravelState`)
Every node reads from and writes only its own fields in a strongly typed `TypedDict` state:
- `messages`: Append-only message history (`Annotated[list[AnyMessage], operator.add]`)
- `user_query`: Original natural-language trip request
- `flight_results`, `hotel_results`, `weather_results`: Outputs from the three MCP-backed data nodes
- `itinerary`: Drafted day-by-day travel itinerary
- `llm_calls`: Accurate count of LLM invocations across the run

---

## Key Engineering Highlights

- **Multi-Server MCP Architecture (`langchain-mcp-adapters` + `FastMCP`):** Integrates three heterogeneous MCP servers under a single `MultiServerMCPClient`—remote `streamable_http` (**Tavily**), external `stdio` via `uvx` (**AviationStack MCP**), and a custom-built Python **FastMCP** server (`custom_weather_mcp_server.py`)—with one-time tool discovery/caching (`initialize_mcp`) and cross-platform `sys.executable` / `Path` resolution.
- **Token-Budget Guardrails & Concurrent MCP Calls:** Prevents LLM TPM rate-limit (`413`) failures through response token caps (`max_tokens=1500`), Tavily MCP payload parsing/truncation, and explicit context slicing before synthesis prompts, while running independent MCP calls concurrently via `asyncio.gather`.
- **PostgreSQL State Checkpointing:** Integrates `langgraph-checkpoint-postgres` (`PostgresSaver`) over `psycopg` with automatic `sslmode=require` enforcement for hosted PostgreSQL databases (such as Render) and per-session `thread_id` tracking persisted in browser `localStorage`.
- **Resilient Error Handling & Production FastAPI Service:** Wraps external MCP/API stages in per-agent `try/except` fallbacks, validates OpenWeather HTTP status/schemas, serves `POST /api/travel` via FastAPI's threadpool without blocking Uvicorn's event loop, and ships with a Python 3.11 `Dockerfile` pre-configured with `uv` for `uvx` MCP execution.
- **Interactive Web Interface:** Renders Markdown responses via `marked.js`, provides one-click copy and formatted A4 PDF export (`html2pdf.js`), quick-prompt presets, and keyboard submission (`Ctrl + Enter`).

---

## Getting Started (`uv`)

### Prerequisites
- Python **3.11+**
- [`uv`](https://docs.astral.sh/uv/) package manager (also provides `uvx` for running `aviationstack-mcp`)
- API keys for **Groq**, **Tavily**, **AviationStack**, and **OpenWeatherMap**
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
OPENWEATHER_API_KEY=your_openweather_api_key
DATABASE_URL=postgresql://user:password@host:5432/dbname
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
The pipeline gathers aviation, hotel, and destination weather context across the three MCP servers and returns a structured Markdown travel plan (rendered in the UI and exportable as PDF):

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

- **Parallel Agent Branches:** Run `flight_agent`, `hotel_agent`, and `weather_agent` concurrently via LangGraph fan-out/fan-in branches to cut end-to-end latency.
- **Live Fare Pricing Integration:** Integrate a flight-pricing API or MCP server (e.g., Amadeus) alongside AviationStack to return real-time ticket fares and multi-leg pricing.
- **True Multi-Turn Conversational Memory:** Pass prior checkpointed `messages` into the synthesis prompts so users can iteratively refine itineraries (e.g., *"Swap Day 4 to Nikko"* or *"Lower hotel budget"*).
- **Streaming Responses (SSE):** Stream intermediate agent progress and token output to the frontend so users see live stage updates instead of waiting for full graph completion.
- **Connection Pooling & Async DB Driver:** Replace the single synchronous `psycopg.connect` instance with `AsyncPostgresSaver` and `psycopg_pool` for higher concurrency under production load.
- **Automated Test Suite:** Add unit and integration tests covering MCP tool mocking, output truncation, weather server error paths, and route parsing.

---

## License

This project is licensed under the [MIT License](LICENSE).
