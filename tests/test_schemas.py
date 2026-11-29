"""The JSON schemas delivered on Days 4, 11, 23, 25, 26 and 28 are well formed, the sample documents delivered with
them validate against them, and the schema files of Days 23-28 are the ones their modules define.

requirements.txt has no JSON Schema package, so the check is a small validator for the draft-07 keywords these
schemas use. A schema that uses any other keyword fails test_schema_is_well_formed instead of being half checked."""

import importlib
import json
import re

import pytest

from utils import layout

D23, D25, D26, D28 = (f"data/screening_ai_data/day_{n}" for n in (23, 25, 26, 28))
SCHEMAS = {        # schema file -> the sample documents delivered with it
    "data/parser_data/day_04/job_description_schema.json": [],
    "data/parser_data/day_04/resume_schema.json": [],
    "data/parser_data/day_11/structured_academic_profile_schema.json": [],
    f"{D23}/voice_transcript_schema.json": [f"{D23}/sample_voice_transcript.json"],
    f"{D23}/ai_screening_data_structure.json": [f"{D23}/sample_ai_screening_record.json"],
    f"{D25}/structured_answer_schema.json": [f"{D25}/structured_answer_examples.json"],              # a list of 10
    f"{D26}/per_question_score_schema.json": [f"{D26}/per_question_score_examples.json"],            # a list of 6
    f"{D26}/final_screening_score_schema.json": [f"{D26}/final_screening_score_sample.json"],
    f"{D28}/screening_report_schema.json": [f"{D28}/sample_screening_reports/screening_report_CAND-{n}.json"
                                            for n in ("004821", "005102", "005377")],
}
DEFINED_IN = [     # (module, constant, the schema file its __main__ writes)
    ("screening_ai.transcript_data_architecture", "VOICE_TRANSCRIPT_SCHEMA", f"{D23}/voice_transcript_schema.json"),
    ("screening_ai.transcript_data_architecture", "AI_SCREENING_DATA_STRUCTURE_SCHEMA",
     f"{D23}/ai_screening_data_structure.json"),
    ("screening_ai.structured_answer_format", "STRUCTURED_ANSWER_SCHEMA", f"{D25}/structured_answer_schema.json"),
    ("screening_ai.per_question_score_breakdown", "PER_QUESTION_SCORE_SCHEMA", f"{D26}/per_question_score_schema.json"),
    ("screening_ai.final_screening_score_object", "FINAL_SCREENING_SCORE_SCHEMA",
     f"{D26}/final_screening_score_schema.json"),
    ("screening_ai.screening_report_builder", "REPORT_SCHEMA", f"{D28}/screening_report_schema.json"),
]

ANNOTATIONS = {"$schema", "$id", "$comment", "title", "description", "default", "examples"}
CHECKED = {"$ref", "definitions", "type", "enum", "const", "pattern", "format", "minimum", "maximum", "minItems",
           "items", "properties", "required", "additionalProperties", "allOf", "anyOf", "if", "then"}
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
FORMATS = {"date": r"\d{4}-\d\d-\d\d", "email": r"[^@\s]+@[^@\s]+\.[^@\s]+", "uri": r"[a-zA-Z][\w+.-]*:\S+"}


def _load(path):
    with open(layout.abspath(path), encoding="utf-8") as f:
        return json.load(f)


def _by_file_name():
    """Schema documents by the file name of their $id, for references to a sibling schema ("other.json")."""
    found = {}
    for path in SCHEMAS:
        schema = _load(path)
        found[schema.get("$id", path).rsplit("/", 1)[-1]] = schema
    return found


SIBLINGS = _by_file_name()


def _resolve(root, ref):
    """(the schema a $ref points to, the schema document it sits in)."""
    document, _, pointer = ref.partition("#")
    if document:
        root = SIBLINGS[document.rsplit("/", 1)[-1]]
    node = root
    for part in filter(None, pointer.split("/")):
        node = node[part.replace("~1", "/").replace("~0", "~")]
    return node, root


def _is_type(value, name):
    if name in ("number", "integer"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return name == "number" or float(value).is_integer()
    return isinstance(value, TYPES[name])


def errors(value, schema, root, at="$"):
    """The ways value breaks schema (draft-07, for the keywords in CHECKED)."""
    if "$ref" in schema:                                         # draft-07: the other keywords next to $ref are ignored
        yield from errors(value, *_resolve(root, schema["$ref"]), at)
        return
    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(value, n) for n in names):
            yield f"{at}: {type(value).__name__} where the schema has {schema['type']}"
            return
    if "enum" in schema and value not in schema["enum"]:
        yield f"{at}: {value!r} is not one of {schema['enum']}"
    if "const" in schema and value != schema["const"]:
        yield f"{at}: {value!r} is not {schema['const']!r}"
    if isinstance(value, str):
        if "pattern" in schema and not re.search(schema["pattern"], value):
            yield f"{at}: {value!r} does not match {schema['pattern']}"
        if schema.get("format") in FORMATS and not re.fullmatch(FORMATS[schema["format"]], value):
            yield f"{at}: {value!r} is not a {schema['format']}"
    if _is_type(value, "number"):
        if "minimum" in schema and value < schema["minimum"]:
            yield f"{at}: {value} is below {schema['minimum']}"
        if "maximum" in schema and value > schema["maximum"]:
            yield f"{at}: {value} is above {schema['maximum']}"
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            yield f"{at}: fewer than {schema['minItems']} items"
        for i, item in enumerate(value if "items" in schema else []):
            yield from errors(item, schema["items"], root, f"{at}[{i}]")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        yield from (f"{at}: '{name}' is missing" for name in schema.get("required", []) if name not in value)
        for name, item in value.items():
            if name in properties:
                yield from errors(item, properties[name], root, f"{at}.{name}")
            elif schema.get("additionalProperties") is False:
                yield f"{at}: '{name}' is not allowed"
            elif isinstance(schema.get("additionalProperties"), dict):
                yield from errors(item, schema["additionalProperties"], root, f"{at}.{name}")
    for sub in schema.get("allOf", []):
        yield from errors(value, sub, root, at)
    if "anyOf" in schema and all(any(errors(value, sub, root, at)) for sub in schema["anyOf"]):
        yield f"{at}: matches none of the {len(schema['anyOf'])} anyOf shapes"
    if "if" in schema and "then" in schema and not any(errors(value, schema["if"], root, at)):
        yield from errors(value, schema["then"], root, at)


def problems(schema, root, at="#"):
    """What is wrong with a schema document itself: unknown keywords, references that do not resolve, required
    names that are not properties, patterns that do not compile."""
    unknown = set(schema) - ANNOTATIONS - CHECKED
    if unknown:
        yield f"{at}: keyword(s) the validator does not check: {sorted(unknown)}"
    if "$ref" in schema:
        try:
            _resolve(root, schema["$ref"])
        except (KeyError, TypeError):
            yield f"{at}: $ref {schema['$ref']} does not resolve"
    for name in schema.get("type", []) if isinstance(schema.get("type"), list) else [schema.get("type", "object")]:
        if name not in TYPES and name not in ("number", "integer"):
            yield f"{at}: unknown type {name!r}"
    if "properties" in schema:
        yield from (f"{at}: required '{n}' is not a property" for n in schema.get("required", [])
                    if n not in schema["properties"])
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except re.error:
            yield f"{at}: pattern {schema['pattern']!r} does not compile"
    for key in ("properties", "definitions"):
        for name, sub in schema.get(key, {}).items():
            yield from problems(sub, root, f"{at}/{key}/{name}")
    for key in ("items", "additionalProperties", "if", "then"):
        if isinstance(schema.get(key), dict):
            yield from problems(schema[key], root, f"{at}/{key}")
    for key in ("allOf", "anyOf"):
        for i, sub in enumerate(schema.get(key, [])):
            yield from problems(sub, root, f"{at}/{key}/{i}")


def _instances(path):
    document = _load(path)
    return document if isinstance(document, list) else [document]


@pytest.mark.parametrize("path", sorted(SCHEMAS))
def test_schema_is_well_formed(path):
    schema = _load(path)
    assert schema.get("type") == "object" and schema.get("properties"), "not an object schema"
    assert not list(problems(schema, schema))


SAMPLES = [(schema, sample) for schema, samples in SCHEMAS.items() for sample in samples]


@pytest.mark.parametrize("schema_path, sample_path", SAMPLES, ids=[s.rsplit("/", 1)[-1] for _, s in SAMPLES])
def test_sample_matches_its_schema(schema_path, sample_path):
    schema = _load(schema_path)
    for i, instance in enumerate(_instances(sample_path)):
        assert not list(errors(instance, schema, schema, f"$[{i}]"))


@pytest.mark.parametrize("module, constant, path", DEFINED_IN, ids=[c for _, c, _ in DEFINED_IN])
def test_schema_file_is_the_one_its_module_defines(module, constant, path):
    assert _load(path) == json.loads(json.dumps(getattr(importlib.import_module(module), constant)))


def test_the_validator_rejects_broken_documents():
    answer_schema = _load(f"{D25}/structured_answer_schema.json")
    answer = _instances(f"{D25}/structured_answer_examples.json")[0]
    assert not list(errors(answer, answer_schema, answer_schema))
    for change in ({"intent": "maybe"}, {"question_id": "Q12"}, {"intent_confidence": 1.5},
                   {"entities": {"skills": ["python"], "salary": 10}}):
        assert list(errors({**answer, **change}, answer_schema, answer_schema)), change
    final_schema = _load(f"{D26}/final_screening_score_schema.json")
    final = _load(f"{D26}/final_screening_score_sample.json")
    assert not list(errors(final, final_schema, final_schema))
    del final["per_question_scores"][0]["raw_score"]             # checked through the reference to the sibling schema
    assert any("raw_score" in e for e in errors(final, final_schema, final_schema))
