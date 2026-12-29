import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_books_index, ARTIFACTS

DIAC = re.compile(r'[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]')
STOP = {'في','من','على','إلى','عن','و','ف','ثم','أو','أم','ما','لا','ال','كتاب','رسالة','شرح','بيان','ذكر','باب','حديث','أحاديث','جزء','مختصر','مسائل','جواب','فتيا','رسالة','رسالة في','إثبات','الرد','الرد على','على','اهل','أهل','السنة','الجماعة','صفة','معرفة','أسماء','وصفاته','تعالى','تبارك','تعالى','صلى','الله','عليه','وسلم','عز','وجل','رب','الرب','النبي','الإمام','الحافظ','شيخ','الإسلام','أبو','أبي','ابن','بن','القاسم','عبد','محمد'}
def norm(s):
    s = DIAC.sub('', s or '')
    s = re.sub('[أإآٱ]', 'ا', s); s = re.sub('[ىی]', 'ي', s); s = s.replace('ة','ه').replace('ؤ','و').replace('ئ','ي')
    return re.sub(r'\s+', ' ', s).strip()
def toks(s, stop=True):
    s = norm(s)
    s = re.sub(r'[^\w\s]', ' ', s)
    out=[]
    for w in s.split():
        w=w.strip('_')
        if not w: continue
        if w.startswith('ال') and len(w)>4: w=w[2:]
        if stop and w in {norm(x) for x in STOP}: continue
        out.append(w)
    return out
def author_toks(s):
    s=norm(s); s=re.sub(r'[^\w\s]',' ',s)
    out=[]
    for w in s.split():
        if w in {'بن','ابن','ابو','ابي','ام','عبد','الله','الدين','شيخ','الاسلام','الحافظ','الامام'}: continue
        if w.startswith('ال') and len(w)>4: w=w[2:]
        out.append(w)
    return out

def main():
    books=load_books_index()
    seed=json.load(open('data/seed_creed_list.json',encoding='utf-8'))
    stop_norm={norm(x) for x in STOP}
    def core_tokens(text):
        s=norm(text); s=re.sub(r'[^\w\s]',' ',s)
        out=[]
        for w in s.split():
            if w.startswith('ال') and len(w)>4: w=w[2:]
            if w in stop_norm: continue
            out.append(w)
        return set(out)
    def all_tokens(text):
        s=norm(text); s=re.sub(r'[^\w\s]',' ',s)
        return set(w[2:] if w.startswith('ال') and len(w)>4 else w for w in s.split())
    prepared=[]
    for b in books:
        prepared.append((b, all_tokens(b['title']), core_tokens(b['title']), norm(b['title']), author_toks(b['author'])))
    out=[]
    for e in seed:
        st_core=core_tokens(e['title_ar']) or all_tokens(e['title_ar'])
        st_all=all_tokens(e['title_ar'])
        sa=author_toks(e['author_ar']); d=e['death_hijri']
        cands=[]
        for b, bt, bt_core, bnorm, ba in prepared:
            death=b.get('death'); dd = abs(death-d) if isinstance(death,int) and death<1500 else 999
            inter=len(st_core & bt_core)
            recall=inter/len(st_core) if st_core else 0.0
            jac=inter/max(1,len(st_core|bt_core))
            contain=1.0 if norm(' '.join(sorted(st_core))) in bnorm else 0.0
            inter2=len(st_all & bt); rec2=inter2/max(1,len(st_all))
            ainter=len(set(sa)&set(ba)); ascore=ainter/max(1,len(set(sa))) if sa else 0.0
            nisba=1.0 if sa and ba and sa[-1] in ba else 0.0
            title_score=max(recall, 0.9*rec2, contain*0.95)
            score=0.62*title_score + 0.15*jac + 0.18*max(ascore,0.8*nisba) + (0.15 if dd<=1 else (0.08 if dd<=3 else 0.0))
            if title_score >= 0.35 and (dd<=2 or ascore>=0.5 or nisba):
                cands.append((score, b, title_score, ascore, nisba, dd))
        cands.sort(key=lambda x:-x[0])
        top=cands[:3]
        if top:
            score,b,ts,asc,nb,dd=top[0]
            if dd<=1 and ts>=0.7 and (asc>=0.5 or nb): status='auto_strong'
            elif dd<=2 and ts>=0.5 and (asc>=0.4 or nb): status='auto_medium'
            else: status='review'
        else: status='missing'
        rec={'entry_no':e['entry_no'],'seed_title':e['title_ar'],'seed_author':e['author_ar'],'seed_death':d,'status':status,
             'matches':[{'book_id':b['book_id'],'title':b['title'],'author':b['author'],'death':b.get('death'),'category':b['category_name'],'pages':b['page_count'],'dir':b['dir'],'score':round(sc,3),'title_score':round(ts,2),'author_score':round(asc,2),'death_diff':dd} for sc,b,ts,asc,nb,dd in top]}
        out.append(rec)
        print(f"{e['entry_no']:>2} {status:<12} seed=({e['title_ar'][:38]} | {e['author_ar'][:22]} | {d})", flush=True)
        for m in rec['matches'][:2]:
            print(f"      {m['book_id']:>5} {m['score']:.2f} t={m['title_score']:.2f} a={m['author_score']:.2f} d={m['death_diff']} | {m['title'][:60]} | {m['author'][:25]} | {m['category'][:15]}", flush=True)
    open('artifacts/seed_creed_matches.json','w',encoding='utf-8').write(json.dumps(out,ensure_ascii=False,indent=2))
    from collections import Counter
    print('SUMMARY',Counter(x['status'] for x in out))
if __name__=='__main__': main()
