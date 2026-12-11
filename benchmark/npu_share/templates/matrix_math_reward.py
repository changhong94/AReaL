import re
def grade(prompt, completions, prompt_ids, completion_ids, answer, **kwargs):
    from_text=str(completions)
    if '<think>' in from_text and '</think>' not in from_text: return 0.0
    text=from_text.rsplit('</think>',1)[-1]
    kind,expected=answer.split(':',1)
    pattern=r'[A-E]' if kind=='AMC' else r'\d{1,3}'
    boxes=re.findall(r'\\boxed\s*\{\s*(?:\\(?:text|mathrm)\s*\{\s*)?\(?\s*('+pattern+r')\s*\)?\s*\}?\s*\}',text,re.I)
    if not boxes:
        boxes=re.findall(r'(?:final\s+answer|answer)\s*(?:is|:|=)\s*\(?('+pattern+r')\)?[.!]?\s*$',text,re.I)
    if not boxes: return 0.0
    got=boxes[-1]
    return float(got.upper() in expected if kind=='AMC' else int(got)==int(expected))
