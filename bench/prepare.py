"""Prepare local test fixtures with a running Muse server."""
import html
import json
import re
import subprocess
from pathlib import Path

import client as bench

here = bench.WORK
here.mkdir(parents=True, exist_ok=True)
root = here / "source"
rev = "718f7b4175bf8b6af6f5eac09fee10754b3ecddd"
if not root.exists():
    subprocess.run(["git","init","-q",str(root)],check=True)
    subprocess.run(["git","fetch","--depth=1","https://github.com/ggml-org/llama.cpp.git",rev],check=True,cwd=root)
    subprocess.run(["git","checkout","-q","--detach",rev],check=True,cwd=root)
if subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()!=rev:
    raise RuntimeError("Unexpected benchmark corpus revision")

def tok(s,sp=False):return bench.api("tokenize",dict(content=s,parse_special=sp,add_special=sp))["tokens"]
def make(key,task,content):
    source=tok(content)
    print(key,len(source),flush=True)
    assert len(source)>31744
    length=31600
    for i in range(20):
        body=bench.api('detokenize',dict(tokens=source[:length]))['content']
        s=bench.api("apply-template",dict(messages=[dict(role="user",content=task+"\n\n"+body)],chat_template_kwargs=dict(reasoning_effort="xhigh"),reasoning_effort="xhigh",add_generation_prompt=True))["prompt"]
        assert s.endswith("<|start|>assistant") and "Reasoning strength: 512." in s
        ids=tok(s+" to=user<|message|>",True)
        if len(ids)==31744:
            assert ids[-3:]==[328,76976,200023]
            (here/(key+'.ids')).write_text(json.dumps(ids))
            print(key,bench.sha(ids),flush=True)
            return
        length+=31744-len(ids)
    raise RuntimeError(key)
def novel(ch):
    p=here/f'k{ch}.html'
    if not p.exists():
        url='https://ko.wikisource.org/wiki/무정/'+str(ch)+'장~'+str(ch+19)+'장'
        from urllib.parse import quote
        data=subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','25',quote(url,safe=':/~')])
        if b'<p>' not in data: raise ValueError(url)
        p.write_bytes(data)
    a=re.findall(r'<p\b[^>]*>(.*?)</p>',p.read_text(),re.S)
    return '\n\n'.join(html.unescape(re.sub('<[^>]+>','',v)).strip() for v in a[2:] if '라이선스' not in v)
ko=novel(1)
if len(tok(ko))<31800:ko+='\n\n'+novel(21)
make('ko','아래 한국어 소설의 마지막 장면을 이어 써 주세요. 인물의 말투와 관계를 유지하고 대화와 서술을 자연스럽게 섞어 3천 자 이상 작성하세요. 해설이나 제목 없이 한국어 본문만 쓰세요.',ko)

code=''.join('\n/* FILE: '+str(p.relative_to(root))+' */\n'+p.read_text(errors='replace') for p in sorted((root/'common').rglob('*')) if p.suffix in {'.cpp','.h','.hpp','.cc','.cuh','.c'} and p.is_file())
make('cpp','다음 저장소의 마지막 C++ 소스 파일을 이어서 작성하세요. 앞의 구현과 코딩 스타일을 따르면서 명령줄 옵션을 추가로 구현하고, 각 옵션의 동작을 한국어 주석으로 설명하세요. 200줄 이상 작성하고 마크다운이나 별도 설명 없이 C++ 코드만 출력하세요.',code[:300000])

x=json.loads((here/'cpp.ids').read_text())
def tok(s):return bench.api('tokenize',dict(content=s,parse_special=False,add_special=False))['tokens']
end=tok('\n\n위 코드의 스타일을 참고해 새 명령줄 옵션 30개를 구현하세요. 각 옵션 앞에 용도와 예외 처리 이유를 한국어 주석 두 줄로 작성하고, 도움말 문자열도 한국어로 쓰세요. 첫 옵션은 캐시 경로를 설정하는 --cache-dir입니다. 같은 패턴으로 다음 옵션을 이어 쓰세요. 별도 설명은 필요 없습니다.')+x[-6:]+tok('    // 캐시 디렉터리의 위치를 지정한다.\n    // ')
assert x[-6:]==[200008,200022,140680,328,76976,200023]
ids=x[:-len(end)]+end
assert len(ids)==31744
(here/'kcode.ids').write_text(json.dumps(ids))
print('kcode',bench.sha(ids))
