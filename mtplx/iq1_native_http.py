"""Staging loopback OpenAI text adapter for the validated serial IQ1 worker.

Not a production registration: tools, sampling and prefix reuse remain pending.
GPU ownership and memory supervision belong to the caller, as in native tests.
"""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json, os, selectors, subprocess, sys, threading, time, uuid

MODEL_ID = 'deepseek-v4.1-flash-1017-iq1-fast'
CONTEXT = 16531
# Must not exceed the native worker's own admission limit.
MAX_OUTPUT = int(os.environ.get('MTPLX_IQ1_MAX_OUTPUT', '2048'))
# Requests wait this long for the single worker instead of failing with 429.
QUEUE_SECONDS = float(os.environ.get('MTPLX_IQ1_QUEUE_SECONDS', '1800'))
# Fields whose meaning this greedy worker cannot honour. Any other unknown field
# (client metadata such as Quantcode's agentId or cloudTools) is ignored.
REFUSED = {'stop','response_format','logprobs','top_logprobs','logit_bias','prediction','audio','modalities'}

class NativeWorker:
    def __init__(self, binary, tokenizer, stderr, process_receipt=None):
        assert os.environ.get('_GPU_IQ1_WORKER_PROTOCOL_LOCKED') == '1'
        self.context = int(os.environ.get('MAYA_IQ1_CONTEXT', CONTEXT))
        if not 1024 <= self.context <= 131072:
            raise ValueError('Native worker context must be 1024..131072')
        # Keep the old deadline; larger fresh prompts can legitimately take longer to prefill.
        self.event_timeout = max(300, (self.context + 63) // 64)
        self.tokenizer = tokenizer
        self.lock = threading.Lock()
        self.counter = 0
        self.buffer = b''
        self.process = None
        self.selector = selectors.DefaultSelector()
        self.last_request_metrics = None
        try:
            self.process = subprocess.Popen([str(binary)], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=stderr, bufsize=0,
                env={**os.environ, 'MAYA_IQ1_JSONL_WORKER': '1'})
            if process_receipt is not None:
                Path(process_receipt).write_text(json.dumps(dict(pid=self.process.pid,parent_pid=os.getpid(),started_unix=time.time()))+"\n")
            self.selector.register(self.process.stdout, selectors.EVENT_READ)
            ready = self.event()
            if ready != dict(event='ready', protocol=1, context=self.context, sampling='greedy', prefix_reuse=True):
                raise RuntimeError(f'Invalid worker readiness: {ready}')
        except BaseException:
            # Constructor failure must not orphan a loaded native model.
            self.close()
            raise

    def event(self):
        deadline = time.monotonic() + self.event_timeout
        while True:
            if b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                return json.loads(line)
            if time.monotonic() >= deadline:
                raise TimeoutError('Native worker event deadline')
            if not self.selector.select(.25):
                if self.process.poll() is not None:
                    raise RuntimeError(f'Native worker exited {self.process.returncode}')
                continue
            data = os.read(self.process.stdout.fileno(), 65536)
            if not data:
                raise RuntimeError('Native worker closed output')
            self.buffer += data
            if len(self.buffer) > 1 << 20:
                raise RuntimeError('Oversized native event')

    def generate(self, ids, maximum):
        self.counter += 1
        started = time.monotonic(); prefilled = None
        request = dict(prefill_prefix_tokens=getattr(self,'prefill_prefix_tokens',0),cache_prompt=getattr(self,'cache_prompt',True),id=self.counter, prompt_ids=ids, max_tokens=maximum, stop_ids=[1], temperature=0)
        data = (json.dumps(request) + '\n').encode()
        at = 0
        while at < len(data):
            at += os.write(self.process.stdin.fileno(), data[at:])
        while True:
            value = self.event()
            if value.get('id') != self.counter:
                raise RuntimeError('Native request ID mismatch')
            if value['event'] == 'error':
                raise RuntimeError(value['error'])
            if value['event'] == 'prefilled': prefilled=time.monotonic(); cached=value.get('cached_prompt_tokens',0)
            if value['event'] == 'done':
                finished=time.monotonic()
                self.last_request_metrics=dict(prompt_tokens=len(ids),completion_tokens=value['completion_tokens'],cached_prompt_tokens=cached,prefill_wall_s=prefilled-started,decode_wall_s=finished-prefilled,decode_wall_tps=value['completion_tokens']/(finished-prefilled),total_wall_s=finished-started)
            yield value
            if value['event'] == 'done':
                return

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try: self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill(); self.process.wait()
            for pipe in (self.process.stdin,self.process.stdout):
                if pipe is not None: pipe.close()
        self.selector.close()


def prepare(body, tokenizer, chat=True, context=CONTEXT):
    if type(context) is not int or not 1024 <= context <= 131072:
        raise ValueError('Context must be 1024..131072')
    if not isinstance(body,dict): raise ValueError('Expected JSON object')
    refused={k for k in REFUSED if body.get(k) not in (None,[],False)}
    if os.environ.get('MAYA_IQ1_CACHE_REFERENCE_ALLOW')!='1' and 'prefill_prefix_tokens' in body:refused.add('prefill_prefix_tokens')
    if refused: raise ValueError('Unsupported fields: '+', '.join(sorted(refused)))
    if body.get('model')not in {MODEL_ID,os.environ.get('MTPLX_IQ1_MODEL_PATH',MODEL_ID)}: raise ValueError('Unknown model')
    # Sampling settings are accepted but decoding stays greedy.
    if any(body.get(k) is not None and (type(body[k])is bool or not isinstance(body[k],(int,float)))for k in ('temperature','top_p')): raise ValueError('temperature and top_p must be numbers')
    if body.get('n',1)!=1: raise ValueError('One response supported')
    maximum=body.get('max_completion_tokens',body.get('max_tokens'))
    if maximum is None:maximum=MAX_OUTPUT
    if type(maximum)is not int or maximum<1: raise ValueError('max_tokens must be a positive integer')
    maximum=min(maximum,MAX_OUTPUT)
    if type(body.get('stream',False))is not bool or type(body.get('cache_prompt',True))is not bool: raise ValueError('stream and cache_prompt must be booleans')
    tools=body.get('tools') or []
    if not isinstance(tools,list) or any(not isinstance(t,dict)or t.get('type')!='function' or not isinstance(t.get('function',{}).get('name'),str) for t in tools): raise ValueError('Expected function tools')
    if body.get('tool_choice','auto')not in ('auto','none'): raise ValueError('tool_choice supports auto or none')
    if body.get('tool_choice')=='none':tools=[]
    options=body.get('stream_options')or{}
    if not isinstance(options,dict)or set(options)-{'include_usage'}: raise ValueError('Unsupported stream_options')
    if chat:
        messages=body.get('messages')
        if not isinstance(messages,list)or not messages: raise ValueError('messages must be nonempty')
        for m in messages:
            if not isinstance(m,dict)or m.get('role')not in {'system','user','assistant','tool'}: raise ValueError('Invalid message role')
            content=m.get('content')
            if content is not None and not isinstance(content,str):
                if not isinstance(content,list)or any(b.get('type')!='text'for b in content): raise ValueError('Only text content is supported')
        ids=tokenizer.apply_chat_template(messages,tools=tools or None,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
    else:
        if tools:raise ValueError('Tools require chat completions')
        if not isinstance(body.get('prompt'),str):raise ValueError('prompt must be text')
        ids=tokenizer.encode(body['prompt'],add_special_tokens=True)
    if not ids:raise ValueError('Empty prompt')
    # Shrink the output budget to fit rather than rejecting near-full contexts.
    maximum=min(maximum,context-len(ids))
    if maximum<1:raise ValueError(f'Prompt of {len(ids)} tokens exceeds the {context} token context')
    return ids,maximum,tools


def decode_response(text,tools,encoding,finish):
    # Native worker stops before EOS. Restore it for the model's own decoder.
    parsed=encoding.parse_message_from_completion_text(text+encoding.eos_token,thinking_mode='chat')
    calls=parsed.get('tool_calls')or[]
    names={t['function']['name']for t in tools}
    for c in calls:
        f=c['function'];name=f['name']
        if c.get('namespace'):name=c['namespace']+'::'+name
        if name not in names:raise ValueError('Model requested an undeclared tool: '+name)
        if not isinstance(json.loads(f['arguments']),dict):raise ValueError('Tool arguments must be an object')
        f['name']=name;c.pop('namespace',None);c['id']='call_'+uuid.uuid4().hex[:20]
    return dict(role='assistant',content=parsed.get('content')or None,**({'tool_calls':calls}if calls else{})),('tool_calls'if calls else finish)


def handler_for(worker,encoding):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def send_json(self,status,value):
            data=json.dumps(value).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            context=getattr(worker,'context',CONTEXT)
            if self.path=='/v1/models':self.send_json(200,dict(object='list',data=[dict(id=MODEL_ID,object='model',owned_by='local',created=0,loaded=True,state='ready',context_length=context,max_model_len=context)]))
            elif self.path=='/health':self.send_json(200 if worker.process.poll()is None else 503,dict(status='ok'if worker.process.poll()is None else'failed',context=context,prompt_caching=True,tool_calling=True))
            else:self.send_json(404,dict(error=dict(message='Unknown endpoint')))
        def do_POST(self):
            if self.path not in {'/v1/chat/completions','/v1/completions'}:self.send_json(404,dict(error=dict(message='Unknown endpoint')));return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=2<<20:raise ValueError('Invalid body length')
                body=json.loads(self.rfile.read(length));ids,maximum,tools=prepare(body,worker.tokenizer,self.path.endswith('/chat/completions'),context=getattr(worker,'context',CONTEXT))
            except (ValueError,TypeError,KeyError)as e:
                print(f'mtplx-iq1: rejected request: {e}',file=sys.stderr,flush=True)
                self.send_json(400,dict(error=dict(message=str(e),type='invalid_request_error')));return
            if not worker.lock.acquire(timeout=QUEUE_SECONDS):self.send_json(429,dict(error=dict(message='Model busy; queue wait expired',type='rate_limit_error')));return
            headers=False
            try:
                worker.cache_prompt=body.get('cache_prompt',True);worker.prefill_prefix_tokens=body.get('prefill_prefix_tokens',0)
                tokens=[];finish='length';stream=body.get('stream',False)
                rid='chatcmpl-'+uuid.uuid4().hex;created=int(time.time());chat=self.path.endswith('/chat/completions');disconnected=False
                def send(choices,usage=None,error=None):
                    nonlocal disconnected
                    if disconnected:return
                    value=dict(id=rid,object='chat.completion.chunk'if chat else'text_completion',created=created,model=MODEL_ID,choices=choices)
                    if usage is not None:value['usage']=usage
                    if error is not None:value['error']=dict(message=str(error),type='server_error')
                    try:self.wfile.write(('data: '+json.dumps(value,ensure_ascii=False)+'\n\n').encode());self.wfile.flush()
                    except (BrokenPipeError,ConnectionResetError):disconnected=True
                if stream:
                    from tokenizers.decoders import DecodeStream
                    from types import SimpleNamespace
                    from mtplx.server.omlx_bridge.tool_calling import ToolCallStreamFilter
                    decoder=DecodeStream(skip_special_tokens=False)
                    filter=ToolCallStreamFilter(SimpleNamespace(tool_call_start='\n\n<｜DSML｜ calls>',tool_call_end='</｜DSML｜ calls>'))
                    self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Cache-Control','no-cache');self.end_headers();headers=True
                    send([dict(index=0,**({'delta':{'role':'assistant'}}if chat else{'text':''}),finish_reason=None)])
                for event in worker.generate(ids,maximum):
                    if event['event']=='token':
                        tokens.append(event['token'])
                        if stream:
                            piece=decoder.step(worker.tokenizer.backend_tokenizer,event['token'])
                            visible=filter.feed(piece)if piece else''
                            if visible:send([dict(index=0,**({'delta':{'content':visible}}if chat else{'text':visible}),finish_reason=None)])
                    elif event['event']=='done':finish=event['finish_reason'];assert event['completion_tokens']==len(tokens)
                text=worker.tokenizer.decode(tokens,skip_special_tokens=False)
                message,finish=decode_response(text,tools,encoding,finish)
                usage=dict(prompt_tokens=len(ids),completion_tokens=len(tokens),total_tokens=len(ids)+len(tokens),prompt_tokens_details=dict(cached_tokens=worker.last_request_metrics['cached_prompt_tokens']))
                if stream:
                    tail=filter.finish()
                    if tail:send([dict(index=0,**({'delta':{'content':tail}}if chat else{'text':tail}),finish_reason=None)])
                    if message.get('tool_calls'):send([dict(index=0,delta=dict(tool_calls=[dict(index=i,**v)for i,v in enumerate(message['tool_calls'])]),finish_reason=None)])
                    send([dict(index=0,**({'delta':{}}if chat else{'text':''}),finish_reason=finish)])
                    if (body.get('stream_options')or{}).get('include_usage'):send([],usage)
                    if not disconnected:
                        try:self.wfile.write(b'data: [DONE]\n\n');self.wfile.flush()
                        except (BrokenPipeError,ConnectionResetError):pass
                else:self.send_json(200,dict(id=rid,object='chat.completion'if chat else'text_completion',created=created,model=MODEL_ID,choices=[dict(index=0,**({'message':message}if chat else{'text':message['content']or''}),finish_reason=finish)],usage=usage))
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception as e:
                if headers:send([],error=e)
                else:self.send_json(503,dict(error=dict(message=str(e),type='server_error')))
            finally:worker.lock.release()
    return Handler


def serve(worker,port,encoding):
    server=ThreadingHTTPServer(('127.0.0.1',port),handler_for(worker,encoding));server.daemon_threads=True;return server
