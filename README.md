# Agent AI - IT ProposalCheck

Agen NLP untuk cek kelengkapan struktur abstrak proposal informatika sebelum bimbingan.

## Fitur
- Mengenali peran tiap kalimat: latar belakang, tujuan, metode, hasil, dan lainnya
- Menampilkan keyakinan model, skor kesiapan, dan saran perbaikan
- Menandai bagian yang perlu dilengkapi pada teks abstrak
- Menyimpan riwayat screening selama halaman terbuka

## Teknologi
- Dataset: CSAbstruct (AllenAI)
- Model: TF-IDF + Logistic Regression, dibandingkan dengan Word2Vec + BiLSTM
- Antarmuka: Streamlit

## Catatan
Input berupa abstrak bahasa Inggris bidang informatika. Aplikasi ini memeriksa struktur, bukan mutu isi, dan model masih bisa salah menebak.

## Pengembang
Yulia Lestari Ningsih
Teknik Informatika, UIN Sunan Gunung Djati Bandung
