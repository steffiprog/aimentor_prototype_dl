import unittest
from types import SimpleNamespace

from orchestrator_prototype.src.orchestration.tool_validation import validate_tool_reply
from orchestrator_prototype.src.orchestration import knowledge


def reply(name='ask_library_question', args=None, **extra):
    return SimpleNamespace(tool_calls=[{'name':name,'args':args if args is not None else
        {'question_id':'q_visible_action','text':'Что вы сделали?'}}], invalid_tool_calls=[], **extra)


class ToolValidationTests(unittest.TestCase):
    def validate(self, response, candidates=None, asked=None):
        return validate_tool_reply(response, {'q_visible_action'} if candidates is None else candidates,
                                   asked or set(), set(knowledge.QUESTIONS))

    def test_valid_library_and_whitespace(self):
        result = self.validate(reply(args={'question_id':' q_visible_action ', 'text':' Что вы сделали? '}))
        self.assertTrue(result.accepted)
        self.assertEqual(result.args, {'question_id':'q_visible_action','text':'Что вы сделали?'})

    def test_free_only_without_candidates(self):
        self.assertTrue(self.validate(reply('ask_free_question', {'text':'Что было важно?'}), candidates=set()).accepted)
        self.assertEqual(self.validate(reply('ask_free_question', {'text':'Что было важно?'})).reason,'library_question_available')

    def test_malformed_calls_and_unknown_tool(self):
        cases = [
            (SimpleNamespace(tool_calls=[], invalid_tool_calls=[]),'expected_exactly_one_call'),
            (SimpleNamespace(tool_calls=[{},{}], invalid_tool_calls=[]),'expected_exactly_one_call'),
            (SimpleNamespace(tool_calls='bad', invalid_tool_calls=[]),'malformed_tool_calls'),
            (SimpleNamespace(tool_calls=[None], invalid_tool_calls=[]),'malformed_call'),
            (SimpleNamespace(tool_calls=[], invalid_tool_calls=[{'args':'PRIVATE'}]),'unparsed_tool_calls'),
            (reply('unknown',{'question_id':'q_visible_action','text':'PRIVATE'}),'unknown_tool'),
            (reply(['not-a-string'],{}),'unknown_tool'),
        ]
        for response, reason in cases:
            with self.subTest(reason=reason):
                result = self.validate(response)
                self.assertFalse(result.accepted)
                self.assertEqual(result.reason,reason)
                self.assertIsNone(result.args)

    def test_strict_argument_schemas(self):
        cases = [None, [], 'text', {'text':'x'}, {'question_id':3,'text':'x'},
                 {'question_id':True,'text':'x'}, {'question_id':'q_visible_action','text':123},
                 {'question_id':'q_visible_action','text':None},
                 {'question_id':'q_visible_action','text':'  '},
                 {'question_id':'q_visible_action','text':'x'*1001},
                 {'question_id':'q_visible_action','text':'x','secret':'PRIVATE'}]
        for args in cases:
            with self.subTest(args_type=type(args).__name__):
                response = SimpleNamespace(tool_calls=[{'name':'ask_library_question','args':args}], invalid_tool_calls=[])
                self.assertEqual(self.validate(response).reason,'invalid_arguments')
        self.assertEqual(self.validate(reply('ask_free_question',{'text':'x','question_id':'q_visible_action'}),candidates=set()).reason,'invalid_arguments')

    def test_question_permissions(self):
        self.assertEqual(self.validate(reply(args={'question_id':'PRIVATE_UNKNOWN_ID','text':'x'})).reason,'unknown_question_id')
        self.assertEqual(self.validate(reply(args={'question_id':'q_values','text':'x'})).reason,'question_not_a_candidate')
        self.assertEqual(self.validate(reply(),asked={'q_visible_action'}).reason,'question_already_asked')
        telemetry = self.validate(reply(args={'question_id':'PRIVATE_UNKNOWN_ID','text':'x'})).telemetry()
        self.assertNotIn('PRIVATE_UNKNOWN_ID',str(telemetry))
        self.assertIsNone(telemetry['question_id'])

    def test_knowledge_filters_unmatched_and_asked(self):
        self.assertEqual(knowledge.find_questions(['professional_action'],[])[0]['id'],'q_visible_action')
        self.assertEqual(knowledge.find_questions(['professional_action'],['q_visible_action']),[])
        self.assertEqual(knowledge.find_questions(['uncovered_target'],[]),[])
        self.assertEqual(len(knowledge.find_questions([],[])),3)
