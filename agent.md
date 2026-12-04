# Agentic Chatbot System

A robust, extensible multi-agent chatbot system built with **LangGraph** and **Azure OpenAI**. The system uses an orchestrator pattern to route queries to specialized agents based on their expertise.

## Architecture

```
User Query
    ↓
Orchestrator (LLM-based intelligent routing)
    ↓
┌──────────────┬──────────────┬──────────────┬──────────────┐
│   Capitals   │  Arithmetic  │    Sports    │   Weather    │
│    Expert    │    Expert    │    Expert    │   Expert*    │
└──────────────┴──────────────┴──────────────┴──────────────┘
                                                    ↓
                                             * External API
                                               (Open-Meteo)
```

## Components

### 1. **Agents** (`app/agents/`)
- **`config_parser.py`**: Parses `agents.md` and `skills.md` to load enabled agent configurations dynamically
- **`base_agent.py`**: Base class for generic LLM-backed agents with common functionality
- **`orchestrator.py`**: Routes queries to appropriate enabled agents using LangGraph
- **`specialized_agents.py`**: Contains specialized agent implementations such as `WeatherAgent` for weather queries with integrated weather tooling

### 2. **Configuration Files**
- **`agents.md`**: Defines available agents, their expertise, keywords, prompts, and enabled status
- **`skills.md`**: Defines documented skills/capabilities for each agent and exposes them through the agent listing

### 3. **API Endpoints** (`app/routers/llm.py`)
- **`POST /api/llm/chatbot/query`**: Send query to chatbot
- **`GET /api/llm/chatbot/agents`**: List all available agents
- **`POST /api/llm/generate`**: Direct Azure Foundry/Azure OpenAI text generation endpoint
- **`POST /api/llm/chat`**: Direct chat completion endpoint, with streaming support when requested
- **`GET /api/llm/models`**: Return configured model identity information

### 4. **External Tools** (`app/agents/tools.py`)
- **`WeatherTool`**: Integrates with Open-Meteo API for current weather data
- Supports geocoding (city name → coordinates) using OpenStreetMap Nominatim
- Provides current temperature, humidity, feels-like temperature, and conditions
- Records weather tool calls as `geocode_city` and `get_current_weather` when the chatbot weather flow uses the tool-call trace

## Current Agents

### 🌍 Capitals Expert
- **Expertise**: World capitals, geography, capital city information
- **Keywords**: capital, capitals, city, country, geography, location
- **Example**: "What is the capital of France?"

### 🔢 Arithmetic Expert
- **Expertise**: Mathematical calculations, arithmetic operations
- **Keywords**: calculate, math, arithmetic, add, subtract, multiply, divide
- **Example**: "What is 25 * 48?"

### ⚽ Sports Expert
- **Expertise**: Sports, teams, players, matches, statistics
- **Keywords**: sport, sports, game, team, player, football, basketball
- **Example**: "Who won the World Cup in 2022?"

### 🌤️ Weather Expert
- **Expertise**: Current weather data, temperature, current conditions, climate information, and weather concepts. Forecast-related questions are routed to this expert, while the integrated live tool evidenced in the implementation retrieves current conditions.
- **Keywords**: weather, temperature, temp, hot, cold, forecast
- **Example**: "What is the current temperature in Paris?"
- **Special Feature**: ✨ Uses live weather API data to fetch current temperature and conditions when a city can be extracted and geocoded

## How It Works

### Pure LLM-Based Routing (No Keywords)

1. **Query Reception**: User sends a query to `/api/llm/chatbot/query`
2. **LLM Analysis**: Orchestrator sends query to LLM with all enabled agent descriptions
3. **Intelligent Selection**: LLM analyzes query intent and selects appropriate agent (or "none")
4. **Agent Processing**: Selected agent receives query and uses its tools/knowledge to respond
5. **Response**: Agent's response returned with metadata, including selected agent, error status, request ID, routing trace, and any tool calls surfaced by the API
6. **Fallback**: If LLM determines no agent is suitable, system lists available agent capabilities

**Key Point**: The orchestrator uses **zero keyword matching** for routing. All routing decisions are made by the LLM based on semantic understanding of the query and enabled agent descriptions. Keywords still exist in configuration for documentation/reference and parser utilities, but they are not used by the orchestrator routing path.

## Adding New Agents

### Step 1: Update `agents.md`

Add a new section with your agent configuration:

```markdown
### weather_expert
- **Description**: Expert in weather, climate, and meteorology. Provides real-time weather data for cities worldwide.
- **Keywords**: weather, temperature, climate (for documentation only - not used for routing)
- **Prompt**: You are a weather and climate expert. Provide accurate weather information using real-time data when available.
- **Enabled**: true
```

**Important Notes**:
- **Description** is used by the LLM for routing decisions - be specific and clear
- **Keywords** are for documentation/reference only - NOT used in routing logic
- **Prompt** defines the agent's behavior and expertise
- The orchestrator LLM reads descriptions to make routing decisions based on semantic understanding
- For prompt-only/config-driven agents, configuration is enough to create a generic LLM-backed agent. Custom tools or specialized behavior require code changes, as described in **Advanced Customization**.

### Step 2: Update `skills.md`

Define the agent's skills:

```markdown
### weather_expert
**Skills:**
[[FILL: line 110 of the original, a skill bullet before "forecast", e.g. "- **current_weather**: ..."]]
- **forecast**: Provide weather forecasts
- **climate_info**: Climate information and trends
- **weather_patterns**: Explain weather patterns
- **historical_weather**: Historical weather data
```

Skills are surfaced by `GET /api/llm/chatbot/agents` and document the agent's capabilities. For generic agents, behavior still depends on the configured prompt and the LLM. For tool-backed behavior, implement and register the required tool logic.

### Step 3: Restart the Server

That's it for prompt-only/config-driven agents! The system will automatically:
- Load the new agent configuration
- Create an agent instance for the enabled configuration
- Add it to the orchestrator's routing
- Make it available via the API

**No code changes required for generic prompt-driven agents!** Custom tools, APIs, or specialized execution logic still require code changes.

## API Usage

### Send a Query

```bash
POST /api/llm/chatbot/query
Content-Type: application/json

{
  "query": "What is the capital of Japan?",
  "conversation_history": [
    {
      "role": "user",
      "content": "Hello"
    },
    {
      "role": "assistant",
      "content": "Hi! How can I help you?"
    }
  ]
}
```

**Response:**
```json
{
  "response": "The capital of Japan is Tokyo.",
  "agent": "capitals_expert",
  "error": null,
  "tool_calls": [],
  "request_id": "generated-request-uuid",
  "routing_trace": {
    "selected_agent": "capitals_expert",
    "tool_names": []
  }
}
```

Weather responses may include tool-call records when city geocoding and current weather retrieval are used:

```json
{
  "response": "The current temperature in Paris is ...",
  "agent": "weather_expert",
  "error": null,
  "tool_calls": [
    {
      "name": "geocode_city",
      "arguments": {
        "city": "Paris"
      },
      "result": {
        "success": true
      }
    },
    {
      "name": "get_current_weather",
      "arguments": {
        "latitude": 48.8566,
        "longitude": 2.3522
      },
      "result": {
        "success": true
      }
    }
  ],
  "request_id": "generated-request-uuid",
  "routing_trace": {
    "selected_agent": "weather_expert",
    "tool_names": ["geocode_city", "get_current_weather"]
  }
}
```

### List Available Agents

```bash
GET /api/llm/chatbot/agents
```

**Response:**
```json
{
  "agents": [
    {
      "name": "capitals_expert",
      "description": "Expert in world capitals and geography",
      "skills": ["capital_lookup", "country_info", "geography_facts"]
    },
    ...
  ]
}
```

## Adding Skills to Existing Agents

Edit `skills.md` and add new skills under the agent's section:

```markdown
### capitals_expert
**Skills:**
- **capital_lookup**: Look up capitals
- **new_skill**: Description of new capability  # <-- Add here
```

Restart the server to load the new skills. Skills are documentation/capability metadata unless the agent prompt or custom implementation uses them to change behavior.

## Advanced Customization

### Custom Agent Logic

If you need more complex agent behavior beyond basic prompting:

1. Create a new class in `app/agents/` that extends `BaseAgent`
2. Override the `process()` method with custom logic
3. Register it in the orchestrator

### Adding Tools

Agents can be enhanced with external tools (APIs, databases, etc.):

1. **Create the tool** in `app/agents/tools.py`:
   ```python
   class MyCustomTool:
       def my_method(self, param: str) -> Dict:
           # Tool implementation
           return {"result": "data"}
   ```

2. **Create a specialized agent** in `app/agents/specialized_agents.py` that extends `BaseAgent`

3. **Override the `process()` method** to integrate the tool:
   ```python
   class MyAgent(BaseAgent):
       def __init__(self, ...):
           super().__init__(...)
           self.tool = MyCustomTool()

       def process(self, query, conversation_history):
           # Use tool to get data
           data = self.tool.my_method(query)
           # Process with LLM using the data
           return response
   ```

4. **Register in orchestrator** (`app/agents/orchestrator.py`):
   ```python
   if agent_name == "my_agent":
       self.agents[agent_name] = MyAgent(...)
   ```

5. **Add agent to `agents.md` and skills to `skills.md`**

See `WeatherAgent` in `specialized_agents.py` for a complete example!

## Environment Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export AZURE_FOUNDRY_ENDPOINT=your-endpoint
export AZURE_FOUNDRY_API_KEY=your-key
export AZURE_FOUNDRY_DEPLOYMENT=gpt-5.2

# Run server
uvicorn app.main:app --reload
```

The Azure Foundry/OpenAI client also uses the configured endpoint, API key, deployment, optional model setting, and API version from environment-loaded settings.

## Testing

Test individual agents:

```python
from app.agents.orchestrator import AgentOrchestrator
from app.services.azure_foundry import AzureFoundryService

service = AzureFoundryService()
orchestrator = AgentOrchestrator(service)

result = orchestrator.process_query("What is the capital of France?")
print(result["response"])
```

## Benefits of This Architecture

✅ **Intelligent Routing**: Pure LLM-based orchestrator - no keyword matching in the routing path, only semantic understanding
✅ **Extensible**: Add generic prompt-driven agents without changing code
✅ **Maintainable**: Configuration in markdown files
✅ **Scalable**: Each agent is independent
✅ **Robust**: Graceful fallback when no agent is suitable
✅ **Observable**: Responses include which agent handled the query, and chatbot responses can include request IDs, routing traces, and tool-call traces
✅ **Conversational**: Supports conversation history
✅ **Flexible**: Handles natural language variations through LLM intelligence, not routing rules

## Current Limitations and Operational Notes

- Only enabled agents from `agents.md` are loaded by the orchestrator.
- Routing depends on the LLM returning an exact configured agent name or `none`; invalid or unrecognized routing outputs fall back to no selected agent.
- Generic agents are LLM-prompted and do not have external tools unless a specialized implementation is added.
- Weather city extraction is heuristic. It looks for locations using simple preposition/capitalization patterns, so some multi-word or ambiguous locations may not be handled correctly.
- Weather API calls are made only when the weather agent extracts and geocodes a city. A weather query without an extractable city should not call the geocoding or weather APIs.
- Weather tooling uses OpenStreetMap Nominatim for geocoding and Open-Meteo for current weather conditions, with cached/retried requests.
- Weather geocoding failures are handled as sanitized failures, and downstream weather calls are skipped when geocoding fails.
- CORS is configured for local frontend origins including `http://localhost:5173` and `http://localhost:3000`.
- Running through `uvicorn app.main:app --reload` is the documented server command.

## Future Enhancements

- Add memory/context management across conversations
- Implement agent collaboration (agents working together)
- Add streaming responses for chatbot
- Integrate additional external APIs and tools per agent
- Add user feedback loop for agent selection improvement
- Implement agent performance metrics and monitoring
