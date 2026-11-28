"""Part 2 core: tools, tool-call parsing, dataset generation and scoring.

Pure Python (standard library only, no torch), so the tools, the data and the scoring can be checked without a GPU:
    python agent_core.py            # builds data/*.jsonl and runs self-checks

Model-side code (agent loop, LoRA training, evaluation) lives in part2_tool_agent.py.
"""
import ast
import json
import math
import operator
import os
import random
import re

# ================================================================================================================
# 1. Tools. Lookups use made-up data, so the model cannot answer them from memory and must call the tool.
# ================================================================================================================
WEATHER = {  # city -> (temperature in degrees C, condition). Values are invented, not real climate.
    "Oslo": (4, "light rain"), "Lisbon": (17, "sunny"), "Nairobi": (12, "thunderstorms"),
    "Toronto": (-6, "snow"), "Mumbai": (22, "foggy"), "Sydney": (9, "windy"),
    "Cairo": (14, "cloudy"), "Reykjavik": (-2, "clear"), "Lima": (26, "partly cloudy"),
    "Seoul": (7, "heavy rain"), "Berlin": (19, "thunderstorms"), "Cape Town": (11, "foggy"),
    "Denver": (-9, "snow"), "Bangkok": (16, "light rain"), "Dublin": (21, "sunny"),
    "Kyoto": (3, "cloudy"), "Santiago": (28, "clear"), "Helsinki": (8, "windy"),
    "Accra": (13, "heavy rain"), "Vancouver": (24, "partly cloudy"), "Madrid": (-1, "foggy"),
    "Hanoi": (10, "snow"), "Perth": (31, "windy"), "Colombo": (15, "cloudy"),
}
# word that must appear in the final answer for each condition ("rain" accepts "rainy", "light rain", ...)
CONDITION_KEYWORD = {
    "light rain": "rain", "heavy rain": "rain", "sunny": "sun", "snow": "snow", "cloudy": "cloud",
    "partly cloudy": "cloud", "foggy": "fog", "windy": "wind", "thunderstorms": "thunder", "clear": "clear",
}

CATALOG = {  # item -> price in USD (made-up shop)
    "notebook": 3.75, "gel pen": 1.20, "desk lamp": 24.99, "usb cable": 6.49, "coffee mug": 8.25,
    "backpack": 42.00, "water bottle": 12.80, "headset": 59.90, "stapler": 7.15, "mouse pad": 5.60,
    "wireless mouse": 18.40, "keyboard": 34.75, "phone case": 14.30, "umbrella": 16.95, "yoga mat": 22.50,
    "sticky pad": 2.85, "highlighter": 1.65, "power bank": 27.30, "desk chair": 119.00, "monitor stand": 31.20,
}

# unit conversion: canonical name -> (dimension, factor to the base unit). Temperature is handled separately.
UNITS = {
    "km": ("length", 1000.0), "m": ("length", 1.0), "cm": ("length", 0.01), "mm": ("length", 0.001),
    "mile": ("length", 1609.344), "ft": ("length", 0.3048), "inch": ("length", 0.0254), "yard": ("length", 0.9144),
    "kg": ("mass", 1.0), "g": ("mass", 0.001), "lb": ("mass", 0.45359237), "oz": ("mass", 0.028349523125),
    "celsius": ("temperature", None), "fahrenheit": ("temperature", None), "kelvin": ("temperature", None),
}
UNIT_ALIASES = {
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "mi": "mile", "miles": "mile", "feet": "ft", "foot": "ft", "in": "inch", "inches": "inch",
    "yd": "yard", "yards": "yard", "kilogram": "kg", "kilograms": "kg", "kilo": "kg", "kilos": "kg",
    "gram": "g", "grams": "g", "pound": "lb", "pounds": "lb", "lbs": "lb", "ounce": "oz", "ounces": "oz",
    "c": "celsius", "°c": "celsius", "degc": "celsius", "degrees celsius": "celsius", "centigrade": "celsius",
    "f": "fahrenheit", "°f": "fahrenheit", "degf": "fahrenheit", "degrees fahrenheit": "fahrenheit",
    "k": "kelvin", "kelvins": "kelvin",
}
UNIT_NAMES = {  # how a unit is written in a user request
    "km": "kilometers", "m": "meters", "cm": "centimeters", "mm": "millimeters", "mile": "miles", "ft": "feet",
    "inch": "inches", "yard": "yards", "kg": "kilograms", "g": "grams", "lb": "pounds", "oz": "ounces",
    "celsius": "degrees Celsius", "fahrenheit": "degrees Fahrenheit", "kelvin": "kelvin",
}


def _norm_unit(u):
    u = str(u).strip().lower()
    return u if u in UNITS else UNIT_ALIASES.get(u, u)


def _norm_text(s):
    s = re.sub(r"\s+", " ", str(s).strip().lower())
    return re.sub(r"^(the|a|an) ", "", s)


def get_weather(city):
    key = {c.lower(): c for c in WEATHER}.get(_norm_text(city).split(",")[0].strip())
    if key is None:
        return {"error": f"No weather data for '{city}'."}
    t, cond = WEATHER[key]
    return {"city": key, "temperature_c": t, "condition": cond}


def get_price(item):
    lookup = {k: k for k in CATALOG}
    s = _norm_text(item)
    key = lookup.get(s) or (lookup.get(s[:-1]) if s.endswith("s") else None)
    if key is None:
        return {"error": f"'{item}' is not in the catalog."}
    return {"item": key, "price_usd": CATALOG[key]}


_BIN_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.Mod: operator.mod, ast.Pow: operator.pow, ast.FloorDiv: operator.floordiv}
_UN_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval(expr):
    """Evaluate an arithmetic expression (numbers, + - * / // % ** and parentheses only)."""
    expr = str(expr).replace("×", "*").replace("÷", "/").replace("^", "**").replace(",", "")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UN_OPS:
            return _UN_OPS[type(node.op)](ev(node.operand))
        raise ValueError("unsupported expression")

    return ev(ast.parse(expr, mode="eval"))


def _clean_number(x, ndigits):
    x = round(float(x), ndigits)
    return int(x) if x == int(x) else x


def calculator(expression):
    try:
        return {"expression": str(expression), "result": _clean_number(safe_eval(expression), 4)}
    except Exception as e:  # noqa: BLE001 - any parse/eval error becomes a tool error message
        return {"error": f"Could not evaluate '{expression}': {type(e).__name__}."}


def _to_celsius(v, u):
    return v if u == "celsius" else (v - 32) * 5 / 9 if u == "fahrenheit" else v - 273.15


def _from_celsius(c, u):
    return c if u == "celsius" else c * 9 / 5 + 32 if u == "fahrenheit" else c + 273.15


def convert_units(value, from_unit, to_unit):
    fu, tu = _norm_unit(from_unit), _norm_unit(to_unit)
    try:
        v = float(value)
    except (TypeError, ValueError):
        return {"error": f"'{value}' is not a number."}
    if fu not in UNITS or tu not in UNITS:
        return {"error": f"Unknown unit '{from_unit if fu not in UNITS else to_unit}'."}
    if UNITS[fu][0] != UNITS[tu][0]:
        return {"error": f"Cannot convert {UNITS[fu][0]} to {UNITS[tu][0]}."}
    if UNITS[fu][0] == "temperature":
        out = _from_celsius(_to_celsius(v, fu), tu)
    else:
        out = v * UNITS[fu][1] / UNITS[tu][1]
    return {"value": _clean_number(v, 4), "from_unit": fu, "to_unit": tu, "result": _clean_number(out, 2)}


TOOLS = {"get_weather": get_weather, "get_price": get_price, "calculator": calculator, "convert_units": convert_units}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city: temperature in degrees Celsius and a short condition.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name, e.g. 'Oslo'"}}, "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "get_price",
        "description": "Look up the current price in USD of an item in the store catalog.",
        "parameters": {"type": "object", "properties": {
            "item": {"type": "string", "description": "Item name, e.g. 'desk lamp'"}}, "required": ["item"]}}},
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression with + - * / ** and parentheses.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "Arithmetic expression, e.g. '12*(3+4)'"}},
            "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "convert_units",
        "description": "Convert a value between units of length, mass or temperature.",
        "parameters": {"type": "object", "properties": {
            "value": {"type": "number", "description": "The number to convert"},
            "from_unit": {"type": "string", "enum": list(UNITS), "description": "Unit of the value"},
            "to_unit": {"type": "string", "enum": list(UNITS), "description": "Unit to convert to"}},
            "required": ["value", "from_unit", "to_unit"]}}},
]


def execute_tool(name, arguments):
    """Run a tool call. Bad names or arguments return an error dict (fed back to the model), never raise."""
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"Unknown tool '{name}'. Available tools: {', '.join(TOOLS)}."}
    try:
        return fn(**arguments)
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}."}


# ================================================================================================================
# 2. Parsing the model's output. Expected format (Qwen2.5 / Hermes chat template):
#       <tool_call>
#       {"name": "get_weather", "arguments": {"city": "Oslo"}}
#       </tool_call>
# ================================================================================================================
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
BARE_CALL_RE = re.compile(r'"name"\s*:\s*"[A-Za-z_]+"[\s\S]*"(arguments|parameters)"\s*:')


def parse_response(text):
    """Split one assistant message into tool calls and plain text.

    Returns {"calls": [{"name", "arguments"}], "malformed": bool, "content": text outside the tool calls}.
    `malformed` is True when the model tried to call a tool but not in the expected format: a <tool_call> block
    that is not valid JSON with a string "name" and an object "arguments", an unclosed <tool_call>, or a bare
    JSON call with no <tool_call> tags.
    """
    calls, malformed = [], False
    blocks = TOOL_CALL_RE.findall(text)
    for raw in blocks:
        try:
            obj = json.loads(raw.strip())
        except json.JSONDecodeError:
            malformed = True
            continue
        args = obj.get("arguments") if isinstance(obj, dict) else None
        if isinstance(args, str):  # some models emit the arguments object as a JSON string
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = None
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(args, dict):
            calls.append({"name": obj["name"], "arguments": args})
        else:
            malformed = True
    if text.count("<tool_call>") > len(blocks):
        malformed = True  # unclosed tag
    content = TOOL_CALL_RE.sub("", text).strip()
    if not blocks and BARE_CALL_RE.search(text):
        malformed = True  # a JSON tool call without the <tool_call> tags
    return {"calls": calls, "malformed": malformed, "content": content}


# ================================================================================================================
# 3. Dataset. Generated from templates. The test set uses different phrasings (templates) from train/val.
# ================================================================================================================
N_TRAIN = {"weather": 100, "price": 100, "calculator": 100, "convert": 100, "two_step": 100, "no_tool": 120}
N_VAL   = {"weather": 10, "price": 10, "calculator": 10, "convert": 10, "two_step": 10, "no_tool": 10}
N_TEST  = {"weather": 15, "price": 15, "calculator": 15, "convert": 15, "two_step": 15, "no_tool": 25}

T = {  # templates: {category: {"train": [...], "test": [...]}}
    "weather": {
        "train": ["What's the weather like in {city} right now?", "How's the weather in {city} today?",
                  "Can you check the current weather in {city}?", "Is it cold in {city} at the moment?",
                  "Tell me the current temperature in {city}.", "weather {city}",
                  "I'm heading to {city} later, what's the weather there?",
                  "Give me a weather update for {city}, please."],
        "test": ["Any idea what conditions are like over in {city} currently?",
                 "Should I pack a jacket for {city}? What's it like there now?",
                 "Current conditions in {city}, please.", "Look up how warm or cold it is in {city}.",
                 "My friend lives in {city}. What's the weather doing there?"]},
    "price": {
        "train": ["How much does a {item} cost?", "What's the price of the {item}?", "Price check: {item}.",
                  "How much is the {item} in your store?", "Can you look up the price for a {item}?",
                  "What do you charge for a {item}?", "I want to buy a {item}. How much is it?", "{item} price?"],
        "test": ["What would I pay for one {item}?", "Could you find out what the {item} sells for?",
                 "Is the {item} expensive? What's it going for?", "Quote me a price on the {item}.",
                 "Tell me the {item}'s current price."]},
    "calculator": {
        "train": ["What is {expr}?", "Calculate {expr}.", "Compute {expr} for me.", "{expr} = ?",
                  "Can you work out {expr}?", "Please evaluate {expr}."],
        "test": ["Help me with some math: {expr}", "I need the result of {expr}.",
                 "Quick sum: what does {expr} come to?"],
        "train_pct": ["What is {p}% of {n}?", "What's {p} percent of {n}?"],
        "test_pct": ["Find {p} percent of {n}.", "How much is {p}% out of {n}?"],
        "train_split": ["If I split {a} dollars among {b} people, how much does each get?",
                        "What's {a} divided by {b}?"],
        "test_split": ["{a} shared equally between {b} friends is how much each?",
                       "Divide {a} into {b} equal parts. How big is each part?"]},
    "convert": {
        "train": ["Convert {v} {fu} to {tu}.", "How many {tu} is {v} {fu}?", "What is {v} {fu} in {tu}?",
                  "{v} {fu} to {tu}", "I have {v} {fu}; how much is that in {tu}?",
                  "Can you change {v} {fu} into {tu}?"],
        "test": ["Express {v} {fu} in {tu}, please.", "If something is {v} {fu}, what's that in {tu}?",
                 "Turn {v} {fu} into {tu} for me.", "{v} {fu} equals how many {tu}?"]},
    "two_step_price": {
        "train": ["How much do {n} units of the {item} cost altogether?", "What's the total price for {n} x {item}?",
                  "I need {n} of the {item}. What will that cost?", "Total cost of buying {n} {item} units?"],
        "test": ["If I order {n} pieces of the {item}, what's my bill?",
                 "Work out what {n} of the {item} would set me back."]},
    "two_step_weather": {
        "train": ["What's the temperature in {city} in Fahrenheit?", "How warm is it in {city} right now, in °F?",
                  "Give me {city}'s current temperature in Fahrenheit."],
        "test": ["I only understand Fahrenheit. How hot is it in {city} now?",
                 "Tell me {city}'s temperature right now, converted to Fahrenheit."]},
    "capital": {
        "train": ["What is the capital of {c}?", "Which city is the capital of {c}?", "{c}'s capital city?"],
        "test": ["Name the capital city of {c}.", "What city serves as the capital of {c}?"]},
}

CAPITALS = {
    "train": {"France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Egypt": "Cairo", "Canada": "Ottawa",
              "Spain": "Madrid", "Germany": "Berlin", "Kenya": "Nairobi", "Peru": "Lima", "Greece": "Athens",
              "Russia": "Moscow", "China": "Beijing", "Thailand": "Bangkok", "Ireland": "Dublin", "Austria": "Vienna"},
    # Norway/Portugal: their capitals are also weather cities, so these test that the model does not call get_weather
    "test": {"Norway": "Oslo", "Portugal": "Lisbon", "Sweden": "Stockholm", "Poland": "Warsaw",
             "South Korea": "Seoul", "United Kingdom": "London", "Mexico": "Mexico City", "Finland": "Helsinki"},
}

# No-tool requests: (question, reference answer, keyword regexes that must appear, numbers that must appear).
# Several are deliberate distractors that mention weather, prices, units or math but need no tool.
NO_TOOL = {
    "train": [
        ("Hi there!", "Hello! How can I help you today?", [], []),
        ("Thanks, that's all.", "You're welcome! Have a great day.", [], []),
        ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare.", ["shakespeare"], []),
        ("How many days are in a week?", "There are 7 days in a week.", [], [7]),
        ("What does CPU stand for?", "CPU stands for Central Processing Unit.", ["central processing unit"], []),
        ("Write a haiku about rain.", "Soft rain on the roof,\nstreets shine under silver clouds,\nthe city breathes slow.", [], []),
        ("What is a thermometer used for?", "A thermometer is used to measure temperature.", ["temperature"], []),
        ("Why is the sky blue?", "The sky looks blue because air molecules scatter short blue wavelengths of sunlight more than red ones (Rayleigh scattering).", ["scatter"], []),
        ("Tell me a joke.", "Why don't scientists trust atoms? Because they make up everything!", [], []),
        ("What's the boiling point of water in Celsius?", "Water boils at 100 °C at sea level.", [], [100]),
        ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au.", [r"au\b"], []),
        ("Who painted the Mona Lisa?", "The Mona Lisa was painted by Leonardo da Vinci.", ["leonardo|da vinci"], []),
        ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system.", ["jupiter"], []),
        ("How many legs does a spider have?", "A spider has 8 legs.", [], [8]),
        ("Translate 'thank you' into Spanish.", "'Thank you' in Spanish is 'gracias'.", ["gracias"], []),
        ("What's the opposite of hot?", "The opposite of hot is cold.", ["cold"], []),
        ("Suggest a name for a pet cat.", "How about 'Miso'? It's short, cute and easy to call.", [], []),
        ("What do bees make?", "Bees make honey (and beeswax).", ["honey"], []),
        ("Is a tomato a fruit or a vegetable?", "Botanically, a tomato is a fruit, though it is usually cooked as a vegetable.", ["fruit"], []),
        ("What does a calculator do?", "A calculator performs arithmetic such as addition, subtraction, multiplication and division.", ["arithmetic|calculat|math"], []),
        ("What's your name?", "I'm a helpful assistant. You can ask me about the weather, prices, maths or unit conversions.", [], []),
        ("Who was the first person to walk on the Moon?", "Neil Armstrong was the first person to walk on the Moon, in 1969.", ["armstrong"], []),
        ("What language is spoken in Brazil?", "The main language of Brazil is Portuguese.", ["portuguese"], []),
        ("Give me one tip for staying healthy.", "Try to get at least 30 minutes of physical activity most days.", [], []),
        ("Explain inflation in one sentence.", "Inflation is the general rise in prices over time, which lowers what money can buy.", ["price"], []),
        ("What is the freezing point of water in Fahrenheit?", "Water freezes at 32 °F.", [], [32]),
        ("What is an umbrella for?", "An umbrella protects you from rain or strong sun.", ["rain|sun"], []),
        ("How many sides does a hexagon have?", "A hexagon has 6 sides.", [], [6]),
        ("What is the speed of light, roughly?", "Light travels at about 300,000 km per second.", [], [300000]),
        ("Can you recommend a good book?", "'To Kill a Mockingbird' by Harper Lee is a classic worth reading.", [], []),
    ],
    "test": [
        ("Good morning!", "Good morning! What can I do for you?", [], []),
        ("Who discovered penicillin?", "Alexander Fleming discovered penicillin in 1928.", ["fleming"], []),
        ("What does RAM stand for?", "RAM stands for Random Access Memory.", ["random access memory"], []),
        ("Write a two-line poem about sunshine.", "Golden light on waking eyes,\nthe day unfolds in warm surprise.", [], []),
        ("What is a barometer?", "A barometer is an instrument that measures air pressure.", ["pressure"], []),
        ("How many continents are there?", "There are 7 continents.", [], [7]),
        ("What gas do humans need to breathe?", "Humans need oxygen to breathe.", ["oxygen"], []),
        ("Who painted The Starry Night?", "The Starry Night was painted by Vincent van Gogh.", ["gogh"], []),
        ("What does the word 'expensive' mean?", "'Expensive' means costing a lot of money.", ["cost|price|money"], []),
        ("What's the opposite of warm?", "The opposite of warm is cool or cold.", ["cold|cool"], []),
        ("Tell me a fun fact about octopuses.", "Octopuses have three hearts and blue blood.", [], []),
        ("What is the chemical formula of water?", "The chemical formula of water is H2O.", ["h2o|h₂o"], []),
        ("In which ocean is Hawaii located?", "Hawaii is in the Pacific Ocean.", ["pacific"], []),
        ("Which instrument has 88 keys?", "A standard piano has 88 keys.", ["piano"], []),
        ("Thank you so much!", "You're very welcome!", [], []),
        ("How many hours are in a day?", "There are 24 hours in a day.", [], [24]),
        ("What unit is used to measure electrical resistance?", "Electrical resistance is measured in ohms.", ["ohm"], []),
    ],
}

WEATHER_ANSWERS = ["It's currently {t}°C and {cond} in {city}.", "Right now {city} is at {t}°C with {cond}.",
                   "The weather in {city}: {cond}, {t}°C."]
PRICE_ANSWERS = ["The {item} costs ${p}.", "A {item} is ${p}.", "The {item} is priced at ${p}."]
CALC_ANSWERS = ["{expr} = {r}.", "The answer is {r}.", "That comes to {r}."]
CONVERT_ANSWERS = ["{v} {fu} is {r} {tu}.", "That's {r} {tu}.", "{v} {fu} equals {r} {tu}."]
TOTAL_ANSWERS = ["{n} of the {item} cost ${r} in total (${p} each).", "The total for {n} x {item} is ${r}."]
FAHRENHEIT_ANSWERS = ["It's currently {r}°F ({t}°C) in {city}.", "{city} is at {r}°F right now ({t}°C)."]
CAPITAL_ANSWERS = ["The capital of {c} is {cap}.", "{cap} is the capital of {c}."]


def _fmt_money(x):
    return f"{x:.2f}"


def _fmt_num(x):
    return str(_clean_number(x, 4))


def _call(name, **arguments):
    return {"name": name, "arguments": arguments}


def _conversation(request, calls, final):
    """User request -> (assistant tool call -> tool result)* -> assistant final answer, in chat-template format."""
    msgs = [{"role": "user", "content": request}]
    for c in calls:
        msgs.append({"role": "assistant", "content": "",
                     "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]})
        msgs.append({"role": "tool", "name": c["name"], "content": json.dumps(execute_tool(c["name"], c["arguments"]))})
    msgs.append({"role": "assistant", "content": final})
    return msgs


def _make_calc(rng, split):
    kind = rng.choices(["expr", "pct", "split"], weights=[4, 1, 1])[0]
    if kind == "pct":
        p, n = rng.choice([5, 12, 15, 18, 25, 35, 40, 65, 75]), rng.randint(40, 2400)
        req = rng.choice(T["calculator"][f"{split}_pct"]).format(p=p, n=n)
        expr = f"{p}/100*{n}"
    elif kind == "split":
        b = rng.randint(3, 12)
        a = b * rng.randint(20, 400) + rng.choice([0, 0, rng.randint(1, b - 1)])
        req = rng.choice(T["calculator"][f"{split}_split"]).format(a=a, b=b)
        expr = f"{a}/{b}"
    else:
        a, b, c = rng.randint(12, 999), rng.randint(11, 99), rng.randint(2, 60)
        expr = rng.choice([f"{a}*{b}", f"{a}+{b}*{c}", f"({a}-{b})*{c}", f"{a*b}+{c*7}", f"{a}*{b}-{c}",
                           f"({a}+{b})/{c}"])
        req = rng.choice(T["calculator"][split]).format(expr=expr)
    r = calculator(expr)["result"]
    tol = 0.0 if float(r) == int(r) else 0.001
    return req, [_call("calculator", expression=expr)], {"numbers": [[r, tol]], "keywords": []}, \
        rng.choice(CALC_ANSWERS).format(expr=expr, r=_fmt_num(r))


def make_example(category, split, rng):
    """One request with its gold tool calls, checks on the final answer and a reference conversation."""
    tsplit = "test" if split == "test" else "train"  # val uses train phrasings; test uses unseen phrasings
    if category == "weather":
        city = rng.choice(list(WEATHER))
        t, cond = WEATHER[city]
        req = rng.choice(T["weather"][tsplit]).format(city=city)
        calls = [_call("get_weather", city=city)]
        checks = {"numbers": [[t, 0.0]], "keywords": [CONDITION_KEYWORD[cond]]}
        final = rng.choice(WEATHER_ANSWERS).format(t=t, cond=cond, city=city)
    elif category == "price":
        item = rng.choice(list(CATALOG))
        p = CATALOG[item]
        req = rng.choice(T["price"][tsplit]).format(item=item)
        calls = [_call("get_price", item=item)]
        checks = {"numbers": [[p, 0.0]], "keywords": []}
        final = rng.choice(PRICE_ANSWERS).format(item=item, p=_fmt_money(p))
    elif category == "calculator":
        req, calls, checks, final = _make_calc(rng, tsplit)
    elif category == "convert":
        fu, tu = rng.choice([("km", "mile"), ("mile", "km"), ("m", "ft"), ("ft", "m"), ("cm", "inch"),
                             ("inch", "cm"), ("kg", "lb"), ("lb", "kg"), ("g", "oz"), ("oz", "g"),
                             ("celsius", "fahrenheit"), ("fahrenheit", "celsius"), ("celsius", "kelvin")])
        v = _clean_number(rng.choice([rng.randint(2, 250), round(rng.uniform(1, 90), 1)]), 1)
        req = rng.choice(T["convert"][tsplit]).format(v=v, fu=UNIT_NAMES[fu], tu=UNIT_NAMES[tu])
        calls = [_call("convert_units", value=v, from_unit=fu, to_unit=tu)]
        r = convert_units(v, fu, tu)["result"]
        checks = {"numbers": [[r, 0.01]], "keywords": []}
        final = rng.choice(CONVERT_ANSWERS).format(v=v, fu=UNIT_NAMES[fu], tu=UNIT_NAMES[tu], r=_fmt_num(r))
    elif category == "two_step":
        if rng.random() < 0.5:  # price lookup, then multiply by the quantity
            item, n = rng.choice(list(CATALOG)), rng.randint(3, 25)
            p = CATALOG[item]
            req = rng.choice(T["two_step_price"][tsplit]).format(n=n, item=item)
            expr = f"{n}*{_fmt_num(p)}"
            total = calculator(expr)["result"]
            calls = [_call("get_price", item=item), _call("calculator", expression=expr)]
            checks = {"numbers": [[total, 0.0]], "keywords": []}
            final = rng.choice(TOTAL_ANSWERS).format(n=n, item=item, r=_fmt_money(total), p=_fmt_money(p))
        else:  # weather lookup, then convert C -> F
            city = rng.choice(list(WEATHER))
            t = WEATHER[city][0]
            req = rng.choice(T["two_step_weather"][tsplit]).format(city=city)
            f = convert_units(t, "celsius", "fahrenheit")["result"]
            calls = [_call("get_weather", city=city), _call("convert_units", value=t, from_unit="celsius",
                                                             to_unit="fahrenheit")]
            checks = {"numbers": [[f, 0.01]], "keywords": []}
            final = rng.choice(FAHRENHEIT_ANSWERS).format(r=_fmt_num(f), t=t, city=city)
    elif category == "no_tool":
        n_cap = len(CAPITALS[tsplit])
        if rng.random() < n_cap / (n_cap + len(NO_TOOL[tsplit])):
            c, cap = rng.choice(list(CAPITALS[tsplit].items()))
            req = rng.choice(T["capital"][tsplit]).format(c=c)
            checks = {"numbers": [], "keywords": [re.escape(cap.lower())]}
            final = rng.choice(CAPITAL_ANSWERS).format(c=c, cap=cap)
        else:
            req, final, kws, nums = rng.choice(NO_TOOL[tsplit])
            checks = {"numbers": [[x, 0.0] for x in nums], "keywords": kws}
        calls = []
    else:
        raise ValueError(category)
    return {"category": category, "request": req, "expected_calls": calls, "checks": checks,
            "reference": final, "messages": _conversation(req, calls, final)}


def build_datasets(seed=42, sizes=None):
    """Train / val / test splits. Requests are unique within a split; test requests never appear in train/val."""
    sizes = sizes or {"train": N_TRAIN, "val": N_VAL, "test": N_TEST}
    rng = random.Random(seed)
    out, seen = {}, set()
    for split in ["test", "val", "train"]:  # test first so it gets the unique draws; no_tool train may repeat
        rows = []
        for cat, n in sizes[split].items():
            made, tries = 0, 0
            while made < n:
                ex = make_example(cat, split, rng)
                tries += 1
                key = ex["request"].lower()
                # allow repeats only in train, and only once the unique pool is exhausted (small no-tool bank)
                if key in seen and not (split == "train" and tries > 50 * n):
                    continue
                if split != "train" or key not in seen:
                    seen.add(key)
                ex["id"] = f"{split}-{cat}-{made:03d}"
                ex["split"] = split
                rows.append(ex)
                made += 1
        rng.shuffle(rows)
        out[split] = rows
    return out


def save_jsonl(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ================================================================================================================
# 4. Scoring
# ================================================================================================================
NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def numbers_in(text):
    text = text.replace("−", "-").replace("–", "-")
    out = []
    for m in NUM_RE.finditer(text):
        try:
            out.append(float(m.group().replace(",", "")))
        except ValueError:
            pass
    return out


def _close(a, b, rel_tol):
    return abs(a - b) <= max(rel_tol * abs(b), 0.011)


def answer_correct(text, checks):
    if not text or not text.strip():
        return False
    found = numbers_in(text)
    for value, tol in checks["numbers"]:
        if not any(_close(x, float(value), tol) for x in found):
            return False
    return all(re.search(r"(?i)\b(?:" + kw + ")", text) for kw in checks["keywords"])


def args_match(name, got, exp):
    """Does a predicted call's arguments match the gold arguments (with light normalisation)?"""
    try:
        if name == "calculator":
            return _close(float(safe_eval(got["expression"])), float(safe_eval(exp["expression"])), 1e-6)
        if name == "convert_units":
            return (_close(float(got["value"]), float(exp["value"]), 1e-6)
                    and _norm_unit(got["from_unit"]) == _norm_unit(exp["from_unit"])
                    and _norm_unit(got["to_unit"]) == _norm_unit(exp["to_unit"]))
        if name == "get_weather":
            return _norm_text(got["city"]).split(",")[0].strip() == _norm_text(exp["city"])
        if name == "get_price":
            g = _norm_text(got["item"])
            return g == exp["item"] or (g.endswith("s") and g[:-1] == exp["item"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError, SyntaxError):
        return False
    return False


def call_matches(got, exp):
    return got["name"] == exp["name"] and args_match(exp["name"], got["arguments"], exp["arguments"])


def score_example(ex, trace):
    """Metrics and failure category for one test request.

    trace = {"turns": [{"raw", "calls", "malformed", "results"}], "final": str or None, "hit_max_steps": bool}
    Metrics (None where not applicable):
      valid     tool-needed requests: the first response parses as a tool call in the expected format
      correct   tool-needed requests: the executed calls are exactly the gold calls (right tools, right args, in order)
      abstained no-tool requests: answered without calling any tool
      success   end to end: the final answer is correct (and, for no-tool requests, no tool was called)
    """
    needs_tool = bool(ex["expected_calls"])
    turns = trace["turns"]
    first = turns[0] if turns else {"calls": [], "malformed": False, "raw": ""}
    made = [c for t in turns for c in t["calls"]]
    any_malformed = any(t["malformed"] for t in turns)
    final_ok = answer_correct(trace.get("final") or "", ex["checks"])
    exp = ex["expected_calls"]

    r = {"needs_tool": needs_tool, "n_calls": len(made), "valid": None, "correct": None,
         "first_correct": None, "abstained": None}
    if needs_tool:
        r["valid"] = bool(first["calls"]) and not first["malformed"]
        r["first_correct"] = bool(made) and call_matches(made[0], exp[0])
        r["correct"] = len(made) == len(exp) and all(call_matches(g, e) for g, e in zip(made, exp))
        r["success"] = final_ok
    else:
        r["abstained"] = not made and not any_malformed
        r["success"] = r["abstained"] and final_ok

    # failure category (None = no failure on any metric)
    passed = r["success"] and (r["correct"] if needs_tool else r["abstained"])
    if passed:
        cat = None
    elif any_malformed:
        cat = "wrong_format"
    elif not needs_tool:
        cat = "unnecessary_call" if made else "wrong_answer"
    elif not made:
        cat = "no_call"
    elif made[0]["name"] != exp[0]["name"]:
        cat = "wrong_tool"
    elif not call_matches(made[0], exp[0]):
        cat = "wrong_argument"
    elif trace.get("hit_max_steps"):
        cat = "loop_limit"
    elif len(made) < len(exp):
        cat = "incomplete_chain"
    elif not r["correct"]:
        # first call right; a later call is wrong or extra
        later = [(g, e) for g, e in zip(made[1:], exp[1:]) if not call_matches(g, e)]
        cat = "wrong_tool" if later and later[0][0]["name"] != later[0][1]["name"] else \
            "wrong_argument" if later else "extra_call"
    else:
        cat = "ignored_result"  # every call right, but the final answer does not state the tool's result
    r["category"] = cat
    return r


FAILURE_CATEGORIES = {
    "wrong_format": "tried to call a tool, but the output does not parse as <tool_call>{json}</tool_call>",
    "no_call": "a tool was needed but the model answered directly (guessed or computed itself)",
    "wrong_tool": "called a tool other than the one needed",
    "wrong_argument": "right tool, wrong or missing arguments",
    "incomplete_chain": "two-step request: stopped after the first call",
    "extra_call": "all needed calls right, plus unnecessary extra calls",
    "loop_limit": "still calling tools when the step limit was reached",
    "ignored_result": "all calls right, but the final answer does not state the tool's result",
    "unnecessary_call": "no tool was needed, but the model called one",
    "wrong_answer": "no tool needed and none called, but the answer is wrong",
}


# ================================================================================================================
# 5. Self-check: build the data and verify that every gold trace scores as a pass.
# ================================================================================================================
def _gold_trace(ex):
    turns = []
    for c in ex["expected_calls"]:
        turns.append({"raw": "", "calls": [c], "malformed": False, "results": [execute_tool(c["name"], c["arguments"])]})
    turns.append({"raw": ex["reference"], "calls": [], "malformed": False, "results": []})
    return {"turns": turns, "final": ex["reference"], "hit_max_steps": False}


def self_check(data):
    for split, rows in data.items():
        for ex in rows:
            s = score_example(ex, _gold_trace(ex))
            assert s["category"] is None, (ex["request"], ex["reference"], s)
    assert not {e["request"].lower() for e in data["test"]} & {e["request"].lower() for e in data["train"] + data["val"]}
    p = parse_response('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n</tool_call>')
    assert p["calls"] == [{"name": "get_weather", "arguments": {"city": "Oslo"}}] and not p["malformed"]
    assert parse_response('{"name": "get_weather", "arguments": {"city": "Oslo"}}')["malformed"]
    assert parse_response("<tool_call>{name: get_weather}</tool_call>")["malformed"]
    assert not parse_response("It is 4°C in Oslo.")["malformed"]
    assert calculator("2**1000")["error"] and convert_units(1, "kg", "km")["error"]


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    data = build_datasets(seed=42)
    self_check(data)
    for split, rows in data.items():
        save_jsonl(rows, os.path.join(here, "data", f"{split}.jsonl"))
        counts = {}
        for r in rows:
            counts[r["category"]] = counts.get(r["category"], 0) + 1
        print(f"{split:5s} {len(rows):4d}  {counts}")
    print("self-check passed; wrote data/{train,val,test}.jsonl")
