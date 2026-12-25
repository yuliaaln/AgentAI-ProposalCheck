import html, json, re, urllib.request
import numpy as np, pandas as pd, nltk, streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

st.set_page_config(page_title="Agent AI - IT ProposalCheck", layout="centered")

URL="https://raw.githubusercontent.com/allenai/sequential_sentence_classification/master/data/CSAbstruct/"
def load(split):
    rows=[]
    for line in urllib.request.urlopen(URL+split+".jsonl"):
        d=json.loads(line)
        rows+=zip(d["sentences"], d["labels"])
    return pd.DataFrame(rows, columns=["text","label"])

def clean(t):
    t=re.sub(r"https?://\S+|www\.\S+"," ",t)
    return re.sub(r"\s+"," ",t).strip()
def tokens(t):
    return re.findall(r"[a-z]+|\d+", clean(t).lower())

# Kalibrasi: satu parameter T dicari pada data dev. Peran yang ditebak tidak berubah.
def kalibrasi(p,T):
    q=p**(1/T)
    return q/q.sum(axis=1,keepdims=True)
def cari_T(p,y):
    return min(np.arange(0.2,1.51,0.01), key=lambda T: -np.log(kalibrasi(p,T)[np.arange(len(y)),y]).mean())

@st.cache_resource(show_spinner="Menyiapkan model...")
def get_model():
    nltk.download("punkt_tab", quiet=True)
    train=load("train")
    m=make_pipeline(TfidfVectorizer(tokenizer=tokens, token_pattern=None, ngram_range=(1,2), min_df=2, sublinear_tf=True),
                    LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced"))
    m.fit(train.text, train.label)
    dev=load("dev")
    return m, cari_T(m.predict_proba(dev.text), np.searchsorted(m.classes_, dev.label))

model,T=get_model()
LABELS=list(model.classes_)

NAMA={"background":"Latar belakang","objective":"Tujuan","method":"Metode","result":"Hasil","other":"Lainnya"}
BOBOT={"background":25,"objective":30,"method":30,"result":15}
SARAN={"background":"Tambahkan 1-2 kalimat masalah, mis. 'Students often struggle to ... because ...'.",
 "objective":"Nyatakan tujuan secara eksplisit, mis. 'This study aims to ...'.",
 "method":"Jelaskan data, algoritma, dan evaluasi, mis. 'We will train ... and evaluate it using ...'.",
 "result":"Tambahkan hasil yang diharapkan, mis. 'The results are expected to show that ...'."}
AMBANG=0.6

# Ruang lingkup: minimal 2 istilah informatika yang berbeda
ISTILAH=re.compile(r"\b(algorithms?|software|comput(?:er|ing|ational)|programming|machine learning|deep learning|"
    r"neural networks?|artificial intelligence|data mining|datasets?|natural language|nlp|computer vision|chatbots?|"
    r"(?:web|mobile)(?:-based)?|applications? programming|databases?|information systems?|decision support systems?|"
    r"user interfaces?|cybersecurity|encryption|cloud|internet of things|iot|blockchain|xgboost|random forest|"
    r"support vector|transformers?|bert|lstm|cnn)\b", re.I)

def istilah_informatika(text):
    return sorted({m.lower() for m in ISTILAH.findall(clean(text))})

AWALAN={"background":"'... is a common problem because ...'","objective":"'This study aims to ...'",
        "method":"'We use ... to ...'","result":"'The results show that ...'","other":"kaitkan dengan masalah, tujuan, metode, atau hasil"}

ISIAN={"background":"[Latar belakang: masalah apa yang terjadi, dan mengapa penting?]",
 "objective":"This study aims to [tujuan penelitian].",
 "method":"We use [data] and [algoritma], then evaluate the model using [metrik].",
 "result":"The results are expected to show that [hasil yang diharapkan]."}

def kerangka(detail):
    """Teks asli diulang; hal yang perlu dilengkapi disisipkan dalam kurung siku."""
    urut=list(ISIAN)
    baris=[]
    for kal,p,alt in zip(detail["Kalimat"], detail["Peran"], detail.iloc[:,4]):
        l=next((x for x in urut if NAMA[x]==p), None)
        if alt!="-" and l in ("objective","method","result"):
            kal+=f" [Jika ini {p.lower()}, pertegas awalnya, mis. {AWALAN[l]}]"
        baris.append((kal,l))
    ada={l for _,l in baris}
    for l in urut:
        if l not in ada:
            posisi=next((n for n,(_,r) in enumerate(baris) if r and urut.index(r)>urut.index(l)), len(baris))
            baris.insert(posisi,(ISIAN[l],l))
    teks=" ".join(k for k,_ in baris)
    semua=" ".join(detail["Kalimat"])
    # pemeriksaan sederhana untuk rincian yang sering terlupa
    if not re.search(r"datasets?|records|samples|respondents|data (?:of|from)", semua, re.I):
        teks+=" [Tambahkan sumber dan jumlah data, mis. The dataset consists of ... records from ...]"
    if not re.search(r"\d+(?:[.,]\d+)?\s*%[^.]*(?:accura|precision|recall|f1)|(?:accura\w*|precision|recall|f1[- ]score)[^.]*?\d+(?:[.,]\d+)?\s*%|0\.\d+", semua, re.I):
        teks+=" [Tambahkan angka hasil, mis. The model achieves ...% accuracy and ...% F1-score.]"
    return teks

def analyze(text):
    sents=[s for s in nltk.sent_tokenize(clean(text or "")) if len(tokens(s))>=3]
    if not sents:
        return pd.DataFrame(), pd.DataFrame(), "Masukkan abstrak berbahasa Inggris (minimal satu kalimat)."
    P=kalibrasi(model.predict_proba(sents),T); rows=[]; roles=[]; tips=[]
    for i,(s,pr) in enumerate(zip(sents,P),1):
        o=pr.argsort()[::-1]; roles.append(LABELS[o[0]])
        alt=", ".join(f"{NAMA[LABELS[j]]} {pr[j]:.0%}" for j in o[:3]) if pr[o[0]]<AMBANG else "-"
        if pr[o[0]]<AMBANG:
            x,y=LABELS[o[0]],LABELS[o[1]]
            kata=s.split()
            cuplikan=" ".join(kata[:8])+("..." if len(kata)>8 else "")
            tips.append(f'**Kalimat {i}:** "{cuplikan}"  \nTerbaca sebagai **{NAMA[x]}**. Kalau maksudmu **{NAMA[y]}**, coba pola *{AWALAN[y].strip(chr(39))}*.')
        rows.append([i,s,NAMA[LABELS[o[0]]],f"{pr[o[0]]:.0%}",alt])
    detail=pd.DataFrame(rows,columns=["No","Kalimat","Peran","Keyakinan","3 teratas (jika tidak tegas)"])
    porsi=pd.DataFrame([[NAMA[l],roles.count(l),f"{roles.count(l)/len(roles):.0%}"] for l in NAMA],
                       columns=["Bagian","Jumlah kalimat","Porsi"])
    hilang=[l for l in BOBOT if l not in roles]
    skor=sum(BOBOT[l] for l in BOBOT if l in roles)
    out=f"## Skor kesiapan: {skor}/100\n"
    out+="**Bagian belum terdeteksi:** "+(", ".join(NAMA[l] for l in hilang) or "tidak ada")+"\n\n### Saran\n"
    if hilang:
        out+="#### Perlu ditambahkan\n"+"\n".join(f"- **{NAMA[l]}:** {SARAN[l]}" for l in hilang)+"\n\n"
    if tips:
        out+="#### Perlu dicek\nKalau tebakannya sudah sesuai maksudmu, biarkan saja.\n\n"+"\n".join("- "+t for t in tips)+"\n\n"
    if "other" in roles:
        out+="Periksa kalimat berperan 'Lainnya'; hapus jika tidak mendukung proposal.\n\n"
    if not (hilang or tips or "other" in roles):
        out+="Struktur sudah lengkap. Tetap minta masukan dosen pembimbing."
    out+="\n\n*Alat ini memeriksa struktur, bukan mutu isi.*"
    return detail, porsi, out

WARNA={"Latar belakang":"#3b82f6","Tujuan":"#8b5cf6","Metode":"#10b981","Hasil":"#f59e0b","Lainnya":"#6b7280"}

def gabung(x):
    return x[0] if len(x)==1 else ", ".join(x[:-1])+" dan "+x[-1]

def kesimpulan(detail):
    ada=[NAMA[l] for l in BOBOT if NAMA[l] in set(detail["Peran"])]
    hilang=[NAMA[l] for l in BOBOT if NAMA[l] not in ada]
    skor=sum(BOBOT[l] for l in BOBOT if NAMA[l] in ada)
    ragu=int((detail.iloc[:,4]!="-").sum()); n=len(detail)
    t=f"Teks ini terdiri dari {n} kalimat dan memperoleh skor kesiapan {skor} dari 100. "
    if ada: t+=f"Bagian yang terdeteksi adalah {gabung(ada).lower()}. "
    if hilang: t+=f"Bagian {gabung(hilang).lower()} belum terdeteksi, sehingga sebaiknya dilengkapi sebelum diajukan. "
    else: t+="Keempat bagian utama sudah terdeteksi. "
    if ragu:
        t+=f"Namun, {ragu} dari {n} kalimat memiliki keyakinan di bawah {AMBANG:.0%}, jadi peran kalimat tersebut perlu kamu periksa sendiri. "
        if ragu>n/2: t+="Karena sebagian besar kalimat tidak tegas, skor ini sebaiknya dibaca sebagai perkiraan awal. "
    else: t+="Model cukup yakin terhadap peran semua kalimat. "
    return t+"Pemeriksaan ini hanya menilai struktur, bukan kebenaran atau mutu isi, sehingga masukan dosen pembimbing tetap diperlukan."

WARNA={"Latar belakang":"#2F6C99","Tujuan":"#8C5E8A","Metode":"#4F7F6B","Hasil":"#C58A1C","Lainnya":"#7A7068"}
st.markdown("""<style>
.stApp{background:#EEF6FC;color:#1F3347}
[data-testid="stSidebar"]{background:#DCECF8;border-right:3px solid #A6C8E2}
.block-container{max-width:820px;padding-top:3rem;padding-bottom:1rem}
.kepala{background:#A6C8E2;color:#14293D;padding:22px 26px;border-radius:4px 28px 4px 4px;margin-bottom:18px}
.kepala b{font-family:Georgia,serif;font-size:2rem;display:block}
.alur{display:flex;flex-wrap:wrap;gap:10px;margin:6px 0 18px}
.alur div{flex:1;min-width:140px;background:#fff;border:1px solid #C5DCEE;border-radius:4px 16px 4px 4px;padding:12px}
.alur span{font-family:Georgia,serif;font-size:1.6rem;color:#2F6C99;display:block}
.stButton button{border:1px solid #A6C8E2;background:#fff;color:#1F3347}
.stButton button:hover{background:#A6C8E2;border-color:#A6C8E2;color:#14293D}
[data-testid="stChatInput"]>div{border:2px solid #A6C8E2;background:#fff}
.stProgress [role="progressbar"]>div>div>div{background-color:#A6C8E2}
mark{background:#CBE2F4;color:#14293D;border-radius:3px;padding:0 3px}
.kartu{background:#fff;border-left:5px solid;border-radius:4px;padding:10px 14px;margin-bottom:12px}
.cek{display:flex;flex-wrap:wrap;gap:10px;margin:6px 0 20px}
.cek div{flex:1;min-width:130px;background:#fff;border-top:5px solid;border-radius:4px;padding:8px 12px}
.cek small{display:block;opacity:.75}

/* efek kaca dan bayangan */
.stApp{background:radial-gradient(circle at 12% 8%,#A6C8E2 0,transparent 40%),radial-gradient(circle at 92% 35%,#FFECEC 0,transparent 42%),radial-gradient(circle at 35% 95%,#FFECEC 0,transparent 40%),#F9F8FB;background-attachment:fixed}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(255,236,236,.7),rgba(166,200,226,.45));backdrop-filter:blur(18px);border-right:1px solid #fff;box-shadow:6px 0 24px rgba(47,108,153,.15)}
.kepala{background:linear-gradient(120deg,#FFECEC,#A6C8E2);border-radius:22px}
.kepala,.alur div,.kartu,.cek div,[data-testid="stExpander"]{backdrop-filter:blur(14px);border-top-left-radius:18px;box-shadow:0 10px 30px rgba(47,108,153,.18),inset 0 1px 0 rgba(255,255,255,.8)}
.alur div,.kartu,.cek div,[data-testid="stExpander"]{background:rgba(255,255,255,.55);border-radius:18px}
.kepala,.alur div{border:1px solid rgba(255,255,255,.85)}
.alur div{transition:transform .2s,box-shadow .2s}
.alur div:hover{transform:translateY(-4px);box-shadow:0 16px 34px rgba(47,108,153,.28)}
.stButton button{background:rgba(255,255,255,.6);border:1px solid #A6C8E2;border-radius:14px;box-shadow:0 4px 14px rgba(47,108,153,.16);transition:.2s}
.stButton button:hover{transform:translateY(-2px);box-shadow:0 8px 20px rgba(47,108,153,.3)}
[data-testid="stChatInput"]>div{background:rgba(255,255,255,.7);border-radius:18px;box-shadow:0 10px 28px rgba(47,108,153,.22)}
@media (prefers-reduced-motion:reduce){.alur div,.stButton button{transition:none}}
</style>
<div class="kepala"><small style="font-weight:600">Agent AI</small><b>IT ProposalCheck</b>Periksa susunan abstrak proposal informatikamu sebelum bimbingan.</div>""", unsafe_allow_html=True)

CONTOH=("Many students submit research proposals with an unclear structure, which delays supervision. "
        "This study aims to develop a web application that checks the completeness of proposal abstracts. "
        "We train a machine learning classifier on a public dataset of computer science abstracts. "
        "The results show that the system can identify missing sections.")
st.session_state.setdefault("riwayat", [])

def buka(teks):
    st.session_state.teks=teks
    if any(t==teks for t,_ in st.session_state.riwayat): return
    skor=None
    if len(istilah_informatika(teks))>=2:
        d=analyze(teks)[0]
        if not d.empty: skor=sum(BOBOT[l] for l in BOBOT if NAMA[l] in set(d["Peran"]))
    st.session_state.riwayat.insert(0,(teks,skor))

kotak_atas=st.container()
with kotak_atas:
    kirim=st.chat_input("Tempel abstrak berbahasa Inggris, lalu tekan Enter")
st.caption("Khusus bidang informatika. Enter untuk memeriksa, Shift + Enter untuk baris baru.")
if kirim: buka(kirim)

a,b,_=st.columns([1,1,1])
a.button("Coba dengan contoh", on_click=buka, args=(CONTOH,), use_container_width=True)
b.button("Periksa yang baru", on_click=lambda: st.session_state.pop("teks", None), use_container_width=True)

with st.sidebar:
    st.subheader("Riwayat screening")
    if not st.session_state.riwayat:
        st.write("Belum ada abstrak yang diperiksa.")
    for n,(teks,skor) in enumerate(st.session_state.riwayat):
        label="Ditolak" if skor is None else f"Skor {skor}"
        st.button(f"{label}: {teks[:45]}...", key=f"r{n}", on_click=buka, args=(teks,), use_container_width=True)
    if st.session_state.riwayat:
        st.button("Hapus riwayat", on_click=lambda: (st.session_state.riwayat.clear(), st.session_state.pop("teks", None)))
        st.caption("Riwayat hilang jika halaman dimuat ulang.")

if "teks" not in st.session_state:
    st.markdown("#### Abstrak yang lengkap memuat")
    st.markdown('<div class="alur">'+"".join(f"<div><span>{n}</span><b>{j}</b><br>{k}</div>" for n,j,k in
        [(1,"Latar belakang","Masalah yang terjadi"),(2,"Tujuan","Yang ingin dicapai"),
         (3,"Metode","Data dan algoritma"),(4,"Hasil","Temuan atau target")])+"</div>", unsafe_allow_html=True)
    st.stop()

if len(istilah_informatika(st.session_state.teks))<2:
    st.error("Teks ini di luar ruang lingkup, atau istilah informatikanya belum jelas. "
             "Sebutkan teknologi atau metodenya, misalnya algoritma, dataset, atau jenis sistem yang dibuat.")
    with st.expander("Teks yang dikirim"):
        st.text(st.session_state.teks)
    st.stop()

detail, porsi, out=analyze(st.session_state.teks)
if detail.empty:
    st.warning(out)
    st.stop()

peran=set(detail["Peran"])
skor=sum(BOBOT[l] for l in BOBOT if NAMA[l] in peran)
st.divider()
st.subheader(f"Skor kesiapan: {skor} dari 100")
st.progress(skor/100)
kotak="".join(
    f'<div style="border-color:{WARNA[NAMA[l]] if NAMA[l] in peran else "rgba(128,128,128,.3)"}">{NAMA[l]}'
    f'<small>{"Terdeteksi" if NAMA[l] in peran else "Belum terdeteksi"}</small></div>' for l in BOBOT)
st.markdown(f'<div class="cek">{kotak}</div>', unsafe_allow_html=True)
with st.expander("Teks yang diperiksa"):
    st.text(st.session_state.teks)

t1,t2,t3=st.tabs(["Saran perbaikan","Peran tiap kalimat","Porsi struktur"])
with t1:
    st.markdown(out.split("### Saran")[1])
    st.markdown("#### Abstrakmu dengan catatan perbaikan")
    st.caption("Teks asli tidak diubah. Lengkapi bagian berwarna dalam kurung siku dengan data penelitianmu, lalu hapus kurungnya.")
    revisi=re.sub(r"(\[[^\]]*\])", r'<mark>\1</mark>', html.escape(kerangka(detail), quote=False))
    st.markdown(f'<div style="line-height:1.8">{revisi}</div>', unsafe_allow_html=True)
with t2:
    for no,kal,p,yakin,alt in detail.values.tolist():
        extra="" if alt=="-" else f"<br><small>Kemungkinan lain: {alt}</small>"
        st.markdown(f'<div class="kartu" style="border-color:{WARNA[p]}"><small>Kalimat {no}: {p}, keyakinan {yakin}</small><br>{html.escape(kal)}{extra}</div>', unsafe_allow_html=True)
with t3:
    for bagian,jml,persen in porsi.values.tolist():
        st.progress(int(persen.rstrip("%"))/100, text=f"{bagian}: {persen} ({jml} kalimat)")

st.subheader("Kesimpulan")
st.info(kesimpulan(detail))