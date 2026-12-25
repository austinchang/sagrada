"""Constrained output must be valid whatever the model would like to say, so here random choices take its place."""
import json
import random

import jsonschema
import pytest
import torch
from served import served_model

from sagrada.guides import GuideCompiler, load_tokenizer, parse_guide

VOCAB, STOP = 512, 2
SCHEMAS = [
    {"type": "string"},
    {"type": "string", "maxLength": 12},
    {"type": "string", "minLength": 2, "maxLength": 5},
    {"type": "string", "pattern": "^[^x]{1,6}$"},
    {"type": "string", "pattern": "^\\S+\\s\\S+$"},
    {"type": "string", "format": "date-time"},
    {"type": "object", "properties": {"a": {"type": "string", "maxLength": 3},
                                      "b": {"type": "integer", "minimum": -5, "maximum": 1200},
                                      "c": {"type": "number"}}, "required": ["a", "b"]},
    {"type": "object", "patternProperties": {"^k[^ ]*$": {"type": "integer"}}, "additionalProperties": False},
    {"type": "object", "propertyNames": {"maxLength": 4}, "additionalProperties": {"type": "boolean"}},
    {"type": "array", "items": {"type": ["string", "null"], "maxLength": 4}, "minItems": 1, "maxItems": 4},
    {"enum": ["a\"b", "tab\there", "x\\y", 5, None, True]},
    {"anyOf": [{"type": "string", "maxLength": 2}, {"$ref": "#/$defs/n"}],
     "$defs": {"n": {"type": "object", "properties": {"z": {"type": "string", "maxLength": 2}}, "required": ["z"],
                     "additionalProperties": False}}},
]


@pytest.fixture(scope="module")
def compiler():
    return GuideCompiler(served_model(), False, VOCAB)


@pytest.mark.parametrize("schema", SCHEMAS, ids=lambda schema: json.dumps(schema)[:50])
def test_random_answers_are_valid_json(compiler, schema):
    import xgrammar

    tokenizer = load_tokenizer(served_model(), False)
    choose = random.Random(json.dumps(schema)).choice
    compiled = compiler._compile(parse_guide("json_schema", schema)[1])
    complete = 0
    for _ in range(25):
        matcher, ids = xgrammar.GrammarMatcher(compiled, override_stop_tokens=[STOP]), []
        while not matcher.is_terminated() and len(ids) < 300:
            mask, scores = xgrammar.allocate_token_bitmask(1, VOCAB), torch.zeros(1, VOCAB)
            matcher.fill_next_token_bitmask(mask)
            xgrammar.apply_token_bitmask_inplace(scores, mask, backend="cpu")
            allowed = torch.nonzero(scores[0] == 0).flatten().tolist()
            if len(ids) > 25:  # steer towards an end
                allowed = [t for t in allowed if t == STOP or set(tokenizer.decode([t])) & set('"}]')] or allowed
            token = choose(allowed)
            assert matcher.accept_token(token)
            if token != STOP:
                ids.append(token)
        text = tokenizer.decode(ids, skip_special_tokens=False)
        if matcher.is_terminated() and "\ufffd" not in text:
            jsonschema.validate(json.loads(text), schema)
            complete += 1
    assert complete > 10
