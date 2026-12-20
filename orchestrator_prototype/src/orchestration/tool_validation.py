"""Структура и допустимость предложения Интервьюера; без оценки смысла вопроса."""
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_QUESTION_LENGTH = 1000
KNOWN_TOOLS = {'ask_library_question', 'ask_free_question'}


class LibraryQuestionArgs(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)
    question_id: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)


class FreeQuestionArgs(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)


@dataclass(frozen=True)
class ToolProposal:
    accepted: bool
    reason: str
    tool: str | None = None
    args: dict | None = None
    call_count: int = 0
    invalid_call_count: int = 0
    selection_valid: bool | None = None
    schema_valid: bool | None = None
    policy_valid: bool | None = None
    safe_question_id: str | None = None

    def telemetry(self):
        # В логи не попадают текст, сырые args и неизвестные имена/идентификаторы.
        return {'accepted': self.accepted, 'validation_reason': self.reason,
                'tool': self.tool, 'call_count': self.call_count,
                'invalid_call_count': self.invalid_call_count,
                'selection_valid': self.selection_valid, 'schema_valid': self.schema_valid,
                'policy_valid': self.policy_valid, 'question_id': self.safe_question_id}


def validate_tool_reply(reply, candidate_ids: set[str], asked: set[str],
                        known_question_ids: set[str]) -> ToolProposal:
    calls = getattr(reply, 'tool_calls', None)
    invalid = getattr(reply, 'invalid_tool_calls', [])
    if not isinstance(calls, list) or not isinstance(invalid, list):
        return ToolProposal(False, 'malformed_tool_calls')
    counts = {'call_count': len(calls), 'invalid_call_count': len(invalid)}
    if invalid:
        return ToolProposal(False, 'unparsed_tool_calls', **counts)
    if len(calls) != 1:
        return ToolProposal(False, 'expected_exactly_one_call', **counts)
    call = calls[0]
    if not isinstance(call, dict):
        return ToolProposal(False, 'malformed_call', **counts)
    name = call.get('name')
    if not isinstance(name, str) or name not in KNOWN_TOOLS:
        return ToolProposal(False, 'unknown_tool', selection_valid=False, **counts)
    base = {**counts, 'tool': name, 'selection_valid': True}
    try:
        schema = LibraryQuestionArgs if name == 'ask_library_question' else FreeQuestionArgs
        args = schema.model_validate(call.get('args')).model_dump()
    except ValidationError:
        return ToolProposal(False, 'invalid_arguments', schema_valid=False, **base)
    base['schema_valid'] = True
    if name == 'ask_library_question':
        qid = args['question_id']
        base['safe_question_id'] = qid if qid in known_question_ids else None
        if qid not in known_question_ids:
            return ToolProposal(False, 'unknown_question_id', policy_valid=False, **base)
        if qid in asked:
            return ToolProposal(False, 'question_already_asked', policy_valid=False, **base)
        if qid not in candidate_ids:
            return ToolProposal(False, 'question_not_a_candidate', policy_valid=False, **base)
    elif candidate_ids:
        return ToolProposal(False, 'library_question_available', policy_valid=False, **base)
    return ToolProposal(True, 'accepted', args=args, policy_valid=True, **base)
