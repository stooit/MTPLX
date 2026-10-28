import json
import pytest
from mtplx.iq1_native_http import MODEL_ID, prepare, decode_response

class Tokenizer:
    def apply_chat_template(self,messages,**kwargs):
        self.messages=messages;self.tools=kwargs['tools'];return [2,3,4]

def tool():
    return {'type':'function','function':{'name':'read_file','parameters':{'type':'object','properties':{'path':{'type':'string'}}}}}

def test_tool_results_and_schemas_are_passed_to_model_template():
    tokenizer=Tokenizer();messages=[{'role':'assistant','content':None,'tool_calls':[{'id':'call1','type':'function','function':{'name':'read_file','arguments':'{"path":"a"}'}}]},{'role':'tool','tool_call_id':'call1','content':'file contents'}]
    ids,maximum,tools=prepare({'model':MODEL_ID,'messages':messages,'tools':[tool()]},tokenizer)
    assert ids==[2,3,4]and maximum==2048 and tokenizer.messages==messages and tokenizer.tools==tools

@pytest.mark.parametrize('override',[{'max_tokens':0},{'temperature':'hot'},{'n':2},{'stop':['x']},{'tools':[{'type':'other'}]},{'stream':'true'},{'tool_choice':'required'}])
def test_invalid_requests_are_rejected_before_inference(override):
    with pytest.raises(ValueError):prepare({'model':MODEL_ID,'messages':[{'role':'user','content':'hi'}],**override},Tokenizer())

class Encoding:
    eos_token='[eos]'
    def parse_message_from_completion_text(self,text,thinking_mode):
        assert text.endswith('[eos]')and thinking_mode=='chat'
        return {'content':'','tool_calls':[{'type':'function','function':{'name':'read_file','arguments':'{"path":"a"}'}}]}

def test_tool_response_is_structured_and_has_an_openai_call_id():
    message,finish=decode_response('tool output',[tool()],Encoding(),'stop')
    assert finish=='tool_calls'and message['tool_calls'][0]['id'].startswith('call_')
    assert json.loads(message['tool_calls'][0]['function']['arguments'])=={'path':'a'}

def test_undeclared_tools_are_rejected():
    with pytest.raises(ValueError,match='undeclared'):decode_response('tool output',[],Encoding(),'stop')

@pytest.mark.parametrize('context',[32768,65536,131072])
def test_context_admission_reserves_output_at_each_long_context_boundary(context):
    class LongTokenizer(Tokenizer):
        def apply_chat_template(self,messages,**kwargs):return [2]*(context-128)
    body={'model':MODEL_ID,'messages':[{'role':'user','content':'long fixture'}],'max_tokens':128}
    ids,maximum,_=prepare(body,LongTokenizer(),context=context)
    assert len(ids)+maximum==context
    _,maximum,_=prepare({**body,'max_tokens':8192},LongTokenizer(),context=context)
    assert maximum==128
    with pytest.raises(ValueError,match='exceeds'):
        prepare(body,LongTokenizer())

@pytest.mark.parametrize('context',[0,131073,True,'131072'])
def test_invalid_context_is_rejected_before_tokenization(context):
    with pytest.raises(ValueError,match='Context'):
        prepare({'model':MODEL_ID,'messages':[{'role':'user','content':'hi'}]},Tokenizer(),context=context)

def test_client_sampling_and_oversized_output_requests_are_served_greedily():
    body={'model':MODEL_ID,'messages':[{'role':'user','content':'hi'}],'max_tokens':32000,'temperature':0.7,'top_p':0.9,'user':'u',
          'agentId':'a','agentCloudTools':[],'cloudTools':[],'isGlobal':False,'longContext':True}
    _,maximum,_=prepare(body,Tokenizer())
    assert maximum==2048
