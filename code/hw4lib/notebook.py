"""Load saved notebook functions and answers."""
import json,types
from pathlib import Path

def load_submission(path,part='all'):
    notebook=json.loads(Path(path).read_text(encoding='utf-8'))
    module=types.ModuleType('student');answers=types.ModuleType('answers')
    exec('from hw4lib.runtime import np, math',module.__dict__)
    module.__load_errors__=[];answers.__load_errors__=[]
    found={'code':0,'answers':0}
    for i,cell in enumerate(notebook.get('cells',[])):
        source=cell.get('source','');source=''.join(source) if isinstance(source,list) else source
        if cell.get('cell_type')!='code':continue
        kind='code' if source.startswith('# GRADED: code') else 'answers' if source.startswith('# GRADED: answers') else None
        if kind is None or part not in ('all',kind):continue
        found[kind]+=1;target=module if kind=='code' else answers
        try:exec(compile(source,str(path)+':cell'+str(i),'exec'),target.__dict__)
        except Exception as exc:target.__load_errors__.append(f'cell {i}: {type(exc).__name__}: {exc}')
    for kind,target in [('code',module),('answers',answers)]:
        if part in ('all',kind) and not found[kind]:target.__load_errors__.append('Missing # GRADED: '+kind+' cells')
    return module,answers

def check(part='all',notebook_path='hw4.ipynb'):
    """Save the notebook first. Checks signatures, small worked examples and answer formats."""
    from .public_checks import run
    try:
        student,answers=load_submission(notebook_path)
        for error in student.__load_errors__+answers.__load_errors__:print('Definition error:',error)
        return run(student,answers,part)
    except Exception as exc:
        print(f'Cannot check saved notebook: {type(exc).__name__}: {exc}')
        print('Save hw4.ipynb and try again.')
        return False

def ready(*names):
    """True when the named notebook functions exist and no longer raise NotImplementedError."""
    import sys
    main=sys.modules['__main__'];missing=[]
    for name in names:
        f=getattr(main,name,None)
        if f is None or 'NotImplementedError' in f.__code__.co_names:missing.append(name)
    if missing:print('Complete and run these functions first:',', '.join(missing))
    return not missing

def me():
    """The notebook namespace, passed to the supplied trainers so they call your functions."""
    import sys
    return sys.modules['__main__']
