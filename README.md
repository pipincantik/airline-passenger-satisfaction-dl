# Prediksi Kepuasan Penumpang Maskapai dengan FNN dan XGBoost

Proyek UAP Machine Learning, Laboratorium Informatika, Universitas Muhammadiyah Malang.

Judul lengkap: *Deep Learning-Based Airline Passenger Satisfaction Prediction Using Feedforward Neural Network and XGBoost with SHAP Explainability*

Live Demo : https://airline-passenger-satisfaction-dl-ft9bcmapprddhayasrgzeqo.streamlit.app/

## 1. Deskripsi Proyek

Kepuasan penumpang menentukan citra dan loyalitas pelanggan sebuah maskapai. Survei kepuasan biasanya baru bisa diolah setelah penumpang selesai terbang, padahal maskapai butuh gambaran lebih awal tentang layanan mana yang perlu dibenahi. Proyek ini mencoba menjawabnya dengan memprediksi apakah seorang penumpang akan *satisfied* atau *neutral/dissatisfied* dari data profil, detail penerbangan, dan rating layanan.

Tujuan proyek:
- Membangun klasifikasi biner kepuasan penumpang dengan dua pendekatan, yaitu Feedforward Neural Network (FNN) dan XGBoost.
- Membandingkan kedua model dengan accuracy, precision, recall, F1-score, dan ROC-AUC.
- Menjelaskan faktor yang paling memengaruhi prediksi dengan SHAP.
- Menyediakan dashboard web interaktif dengan Streamlit.

Dataset: [Airline Passenger Satisfaction (Kaggle)](https://www.kaggle.com/datasets/mysarahmadbhat/airline-passenger-satisfaction). Datanya berisi lebih dari 100.000 baris dan lebih dari 20 kolom, mencakup data profil penumpang (usia, jenis kelamin, tipe pelanggan), data perjalanan (kelas kabin, tujuan perjalanan, jarak, keterlambatan), dan rating berbagai layanan dengan skala 0 sampai 5. Kelas targetnya relatif seimbang.

Tahapan pengolahan data:
- Nama kolom dirapikan dan kolom `id` dibuang karena tidak membawa informasi.
- Nilai kosong pada kolom numerik (terutama keterlambatan kedatangan) diisi dengan median.
- Kolom kategorikal diubah dengan one-hot encoding.
- Data dibagi 80% untuk latih dan 20% untuk uji dengan stratifikasi, lalu fitur distandardisasi. Scaler hanya dipelajari dari data latih supaya tidak terjadi kebocoran data ke data uji.

## 2. Langkah Instalasi

```bash
git clone https://github.com/pipincantik/airline-passenger-satisfaction-dl.git
cd airline-passenger-satisfaction-dl
pip install -r requirements.txt
streamlit run app.py
```

Dashboard akan terbuka di `http://localhost:8501`. Disarankan memakai Python 3.12, sama dengan lingkungan Google Colab yang dipakai saat training, supaya model yang tersimpan bisa dimuat tanpa masalah versi.

Struktur repository:

```
dataset/     data mentah
notebooks/   notebook eksperimen dan training (Google Colab)
models/      model terlatih, scaler, dan metadata
results/     tabel metrik dan grafik evaluasi
app.py       dashboard Streamlit
```

## 3. Deskripsi Model

**Feedforward Neural Network (Keras).** Arsitekturnya terdiri dari tiga hidden layer berukuran 128, 64, dan 32 neuron dengan aktivasi ReLU, dan satu neuron output dengan aktivasi sigmoid untuk probabilitas puas. Untuk mengurangi overfitting dipakai BatchNormalization, Dropout 0,3, dan EarlyStopping yang memantau validation loss. Model dilatih dengan optimizer Adam dan loss binary cross-entropy, dengan batch size 256.

**XGBoost.** Model ini dilatih dua kali, yaitu versi baseline dan versi hasil tuning. Tuning memakai RandomizedSearchCV dengan 10 kombinasi parameter dan 3-fold cross validation, dengan F1-score sebagai ukuran penilaian. Parameter terbaik yang ditemukan: [ISI: tempel hasil `search.best_params_`].

**Explainable AI.** Penjelasan model memakai SHAP (TreeExplainer) pada XGBoost. Dashboard menampilkan ringkasan pengaruh fitur secara global dan grafik waterfall untuk setiap prediksi yang dibuat pengguna.

## 4. Hasil dan Analisis

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| FNN | 0,9454 | 0,9603 | 0,9121 | 0,9356 | 0,9891 |
| XGBoost (baseline) | 0,9637 | 0,9722 | 0,9433 | 0,9575 | 0,9952 |
| XGBoost (tuned) | 0,9649 | 0,9747 | 0,9438 | 0,9590 | 0,9954 |

![Confusion Matrix](results/confusion_matrix.png)

![Kurva Loss FNN](results/fnn_loss.png)

![Ringkasan SHAP](results/shap_summary.png)

**Perbandingan model.** XGBoost unggul dari FNN di semua metrik. Selisih paling besar ada di recall (0,9438 berbanding 0,9121), artinya FNN lebih sering gagal mengenali penumpang yang sebenarnya puas. Precision FNN sendiri cukup tinggi (0,9603), jadi modelnya cenderung berhati-hati: kalau memprediksi puas biasanya benar, tetapi sebagian penumpang puas terlewat. Hasil ini masuk akal karena data berbentuk tabel dengan campuran fitur ordinal (rating 0 sampai 5), kategorikal, dan numerik, yang umumnya cocok untuk model berbasis pohon.

**Pengaruh tuning.** Tuning hanya menaikkan accuracy dari 0,9637 menjadi 0,9649 dan F1 dari 0,9575 menjadi 0,9590. Peningkatannya kecil karena XGBoost baseline sudah bekerja dengan baik, dan ini menunjukkan model sudah stabil terhadap pilihan parameter. Versi tuned tetap dipakai sebagai model utama karena nilainya sedikit lebih baik di seluruh metrik.

**Fitur berpengaruh.** Menurut SHAP, fitur yang paling memengaruhi prediksi adalah [ISI: 3-4 fitur teratas dari grafik SHAP]. Hal ini sejalan dengan logika bisnis penerbangan, karena pengalaman layanan selama perjalanan sangat menentukan kepuasan.

**Catatan dan keterbatasan.**
- Pada kolom rating layanan, nilai 0 berarti layanan tidak berlaku bagi penumpang tersebut, bukan rating terendah.
- Data berasal dari survei satu maskapai, jadi hasilnya belum tentu berlaku untuk maskapai lain.
- Nilai ROC-AUC yang mendekati 1 menunjukkan kedua model memisahkan kelas dengan baik, dan evaluasi dilakukan pada data uji yang tidak pernah dilihat saat training.

## 5. Live Demo

https://airline-passenger-satisfaction-dl-ft9bcmapprddhayasrgzeqo.streamlit.app/