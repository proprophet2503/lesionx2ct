# Paper IEEE Conference: TB CXR → 3D CT (DVG-Diffusion, versi TB)

Compile: **pdfLaTeX + BibTeX**, file utama `main.tex`. Draft sekarang **10 halaman** (batas 10, sudah penuh:
kalau menambah isi, harus memangkas bagian lain).
Semua teks merah = TODO/placeholder. Sebelum submit, ganti `\showtodostrue` jadi `\showtodosfalse`.

## Buka di Overleaf (biar bisa diedit bareng)
1. Overleaf → **New Project → Upload Project** → pilih `paper_ieee_tb_dvg.zip`.
2. Menu → Compiler: **pdfLaTeX**.
3. **Share** → aktifkan *link sharing* → salin link "Anyone with this link can edit" → kirim ke tim.

Alternatif: buka `open_in_overleaf.html` di browser (sudah login Overleaf) → klik tombol. Ini membuat
project satu file (`references.bib` ditanam di awal `main.tex` lewat `filecontents`).

## Struktur metode (revisi 9 Des 2026)
- **B0** = DVG-Diffusion persis seperti rilis (bobot LIDC, tanpa latih TB). Jadi pembanding semua eksperimen.
- **TB-adapted DVG** (Bagian IV-D, Tabel V) = perubahan kita di fork `tb-dvg-diffusion`:
  | Kode | Perubahan | Sumber di repo |
  |---|---|---|
  | M1 | data TB Portals + lung-aware cube + flip sumbu 0 | `dataset/tbportals*.py`, `config/dataset/tbportals*.yaml` |
  | M2 | hanya `fine_model` yang `requires_grad`, jadwal mulai dari 0, seed | fa1608c, 0a44523 |
  | M3 | hook pre-processing DRR (`DVG_PREPRO`) | 2c8e0fe |
  | M4 | mode 1 view (`DVG_VIEWS=1`): lateral disintesis **coarse stage DVG yang beku**, BUKAN XraySyn | 1634d70 |
  | M5 | loss laten berbobot lesi (DVG-L, `+model.lesion_weight`) | patch belum di-commit (Drive `kode_cadang_20261207`) |
  | M6 | spike/grad/weight guard, scan checkpoint, resume, jeda | patch belum di-commit |
  | – | codebook VQ dihitung per potongan (hemat memori, kode identik) | fa1608c |
- Hyperparameter fine-tune dari `train/scripts/train_tbportals.sh` + `eksp4.py`: LR 5e-5, batch 2, 40k langkah,
  simpan tiap 5k, seed 0, pilih checkpoint = rata-rata peringkat 4 metrik di smoke_val.

## TODO (diisi tim)
| Bagian | Isi yang dibutuhkan |
|---|---|
| Author block | cek urutan email = urutan nama; nama departemen final; pembimbing/corresponding author? |
| III-A | kalimat DUA TB Portals + etik |
| IV-G | arsitektur classifier TB/non-TB; samakan split klasifikasi dengan split rekonstruksi; jumlah volume beranotasi |
| V (Study 4) | uji test set (sekali saja, di akhir) |
| VI-B | B0 di test set 275 |
| VI-C | Wilcoxon p untuk val-169 (angka paired yang ada sekarang dari n=196) |
| VI-C, Tabel X/XI | hasil DVG-L α = 2, 5, 10 (belum jalan: kuota disk) |
| VI-D | analisis per negara + sensitivitas tanpa 11 subjek paru terpotong |
| VI-E | Tabel XII + Gambar 5 (hasil 3D generation) |
| VI-F | **verifikasi angka lokalisasi** ke `klasifikasi/LAPORAN_eval.md` & `AUDIT_hasil.md` (sekarang diambil dari catatan memori Claude di Drive, bukan laporan aslinya); jalankan lokalizer di CT rekonstruksi → Tabel XIII + Gambar 6 |
| Akhir | link repo kode, acknowledgment TB Portals (wording wajib), dukungan lab/GPU |

## Referensi
- 56 referensi, **41 dari 2023–2026 (73,2%)**. Kalau menambah referensi lama, jaga rasio ≥70%.
- **Semua 9 paper di folder Drive referensi tim dipakai** (folder berisi 10 PDF; "3D Grad-Cam.pdf" adalah duplikat):
  X-Recon (Neurocomputing 2026, sebelumnya salah tercatat sebagai arXiv 2024), XraySyn (AAAI 2021),
  X2CT-GAN (CVPR 2019), DVG-Diffusion, DeepDRR (MICCAI 2018), DuoLift-GAN (arXiv 2411.07941),
  DeepPulmoTB (Heliyon 2024), SwinUNeLCsT (JKSU-CIS 2024), 3D Grad-CAM (IACIDS 2023, EAI 2024).
  Metadata diambil dari PDF-nya langsung, nomor halaman XraySyn/DeepDRR + arXiv DuoLift dicek ke web.
- Paper dari folder Drive tidak bisa jadi mayoritas karena latar belakang medis (WHO, prevalensi, dosis CT, temuan
  radiologis TB) butuh sumber klinis tersendiri.

## Asal angka hasil
- Tabel X: `hasil/prepro-eval/runs/eksp4_banding_val.csv` (Drive). E1 = rerun E1g1, E3 = rerun E3r.
- Paired CI, tertil beban lesi, plafon VQGAN: `kode/fasel/CATATAN_eksp4.md` (prepro-eval).
- Insiden GPU dan guard: patch `DVG-Diffusion_belum_commit.patch`, `prepro-eval_belum_commit.patch`, memori `sprint4-eksp4-fasel.md`.
- Lokalisasi sextant: memori `lokalisasi-uiip-terlatih-l1.md`, `kandidat-hu-lokalisasi-v6.md`, `tugas-klasifikasi-ct-tb-nontb.md` (perlu diverifikasi, lihat TODO).
