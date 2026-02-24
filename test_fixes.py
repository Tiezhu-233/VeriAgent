"""
Test script to verify fixes against the exact failure patterns
observed in Claims 4-6 of the 10-claim run.
"""
import sys
import json

# Add project root to path
sys.path.insert(0, ".")
from src.agent.agent import FactCheckAgent

parse = FactCheckAgent._parse_tool_call
extract = FactCheckAgent._extract_plain_verdict
strip = FactCheckAgent._strip_post_tool_hallucination
guess = FactCheckAgent._guess_tool_from_args

passed = 0
failed = 0

def test(name, result, expected, detail=""):
    global passed, failed
    ok = result == expected
    status = "PASS" if ok else "FAIL"
    if not ok:
        failed += 1
        print(f"  [{status}] {name}: got {result!r}, expected {expected!r}")
        if detail:
            print(f"         {detail}")
    else:
        passed += 1
        print(f"  [{status}] {name}")


print("=" * 60)
print("1. _guess_tool_from_args: 'title' → web_search")
print("=" * 60)
test("title key", guess({"title": "some query", "url": "", "text": ""}), "web_search")
test("text key", guess({"text": "some query"}), "web_search")
test("query key", guess({"query": "some query"}), "web_search")
test("verdict key", guess({"verdict": "True", "justification": "..."}), "submit_verdict")


print("\n" + "=" * 60)
print("2. _parse_tool_call: model sends {title, url, text} without name")
print("=" * 60)
# Claim 4 pattern: model sends JSON with "title" but no "name"
text_c4 = '''```tool_call
{"title": "Criminals caught and released revolving door policy UK", "url": "", "text": ""}
```'''
tc = parse(text_c4)
test("C4: parsed ok", tc is not None, True)
if tc:
    test("C4: name=web_search", tc["name"], "web_search")
    test("C4: title in args", "title" in tc.get("arguments", {}), True)


print("\n" + "=" * 60)
print("3. _strip_post_tool_hallucination: malformed closings")
print("=" * 60)

# Pattern: }```\nI found that...
text_h1 = '```tool_call\n{"name": "web_search", "arguments": {"query": "test"}}```\nI found that there were 769 recorded incidents'
clean1 = strip(text_h1)
test("backtick-no-newline: hallucination stripped",
     "769 recorded incidents" not in clean1, True,
     f"clean={clean1[:100]}")

# Pattern: }`\n```\nThe data..
text_h2 = '```tool_call\n{"name": "web_search", "arguments": {"query": "test"}}`\n```\nThe data shows'
clean2 = strip(text_h2)
test("backtick-after-brace: hallucination stripped",
     "The data shows" not in clean2, True,
     f"clean={clean2[:100]}")

# Pattern: standard closing with hallucination
text_h3 = 'Let me search.\n```tool_call\n{"name": "web_search", "arguments": {"query": "test"}}\n```\n\nBased on my research, the answer is...'
clean3 = strip(text_h3)
test("standard: hallucination stripped",
     "Based on my research" not in clean3, True,
     f"clean={clean3[:120]}")
test("standard: pre-block preserved",
     "Let me search" in clean3, True)


print("\n" + "=" * 60)
print("4. _extract_plain_verdict: indirect patterns")
print("=" * 60)

# Claim 5 patterns
texts_false = [
    "the claim that police funding cuts lead to an increase in domestic abuse convictions is incorrect",
    "the claim asserting police funding cuts lead to an increase in domestic abuse convictions is inaccurate",
    "the claim linking police funding cuts to a decline in domestic abuse convictions is unfounded",
    "the claim stating police cuts lead to a rise in domestic abuse convictions is unsupported",
    "the claim is not substantiated by available evidence",
    "the claim is actually false based on multiple sources",
    "the claim regarding eight prison assaults per day is misleading",
    "the claim is baseless and contradicted by official data",
    "the claim about crime rates is exaggerated",
    "the claim is unsubstantiated",
    "rendering it False",
]

for t in texts_false:
    v = extract(t)
    test(f"False: '{t[:60]}...'",
         v["verdict"] if v else None, "False")

# Claim 4 patterns (True)
texts_true = [
    "the claim about revolving door policy is accurate",
    "the claim is correct based on government data",
    "the claim is supported by official statistics",
    "the claim is well-founded",
    "the claim is valid",
]

for t in texts_true:
    v = extract(t)
    test(f"True: '{t[:60]}...'",
         v["verdict"] if v else None, "True")


print("\n" + "=" * 60)
print("5. _extract_plain_verdict: direct patterns")
print("=" * 60)

direct_tests = [
    ("=== VERDICT: False ===", "False"),
    ("Verdict: True", "True"),
    ("verdict is Mixture", "Mixture"),
    ("I conclude this claim is False", "False"),
    ("I classify this as Unverifiable", "Unverifiable"),
    ('classify the claim as False', "False"),
]
for text, expected in direct_tests:
    v = extract(text)
    test(f"Direct: '{text[:50]}'",
         v["verdict"] if v else None, expected)


print("\n" + "=" * 60)
print("6. Forced submission: combined text extraction")
print("=" * 60)
# Simulate 3 turns of text without tool calls — the combined text
# should contain extractable verdicts even if individual turns are ambiguous
turn1 = "The evidence suggests some issues with this claim."
turn2 = "After reviewing multiple sources, I find the data doesn't support it."
turn3 = "In conclusion, the claim is incorrect based on available evidence."
combined = "\n".join([turn1, turn2, turn3])
v_combined = extract(combined)
test("Combined 3 turns", v_combined["verdict"] if v_combined else None, "False")


print("\n" + "=" * 60)
print(f"RESULTS: {passed} passed, {failed} failed")
print("=" * 60)
sys.exit(1 if failed > 0 else 0)
