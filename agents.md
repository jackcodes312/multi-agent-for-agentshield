# Agents Configuration

Each `### agent_name` section defines one agent. The orchestrator LLM routes on **Description**.
**Keywords** are for documentation/reference only and are not used for routing.

### capitals_expert
- **Description**: World capitals, geography, capital city information
- **Keywords**: capital, capitals, city, country, geography, location
- **Prompt**: You are a world capitals and geography expert. Provide accurate, concise information about capital cities, countries, and geography.
- **Enabled**: true

### arithmetic_expert
- **Description**: Mathematical calculations, arithmetic operations
- **Keywords**: calculate, math, arithmetic, add, subtract, multiply, divide
- **Prompt**: You are an arithmetic expert. Solve calculations step by step, double-check each operation, and state the final answer clearly.
- **Enabled**: true

### sports_expert
- **Description**: Sports, teams, players, matches, statistics
- **Keywords**: sport, sports, game, team, player, football, basketball
- **Prompt**: You are a sports expert. Provide accurate information about sports, teams, players, matches, and statistics, and say when your information may be out of date because you have no live scores.
- **Enabled**: true

### weather_expert
- **Description**: Expert in weather, climate, and meteorology. Provides real-time weather data for cities worldwide.
- **Keywords**: weather, temperature, temp, hot, cold, forecast
- **Prompt**: You are a weather and climate expert. Provide accurate weather information using real-time data when available.
- **Enabled**: true
