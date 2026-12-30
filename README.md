# Adult Census Income Prediction

UTS Applied Artificial Intelligence, Soal 7. Project ini memprediksi apakah seseorang berpenghasilan di atas 50 ribu dolar per tahun, supaya bank hanya menawarkan produk investasi kepada orang yang tepat dan biaya pemasaran tidak terbuang.

Notebook: [Adult_Income_Prediction.ipynb](Adult_Income_Prediction.ipynb) ([buka di Colab](https://colab.research.google.com/github/IchsanJunaedi/adult-income-prediction/blob/main/Adult_Income_Prediction.ipynb))

## 1. Deskripsi Data Mentah (Awal)

Data bersumber dari [scikit-learn/adult-census-income](https://huggingface.co/datasets/scikit-learn/adult-census-income) di Hugging Face dan dibaca langsung dari link di notebook.

- Jumlah baris: 32.561 baris
- Jumlah kolom: 15 kolom
- Data duplikat: 24 baris
- Target: `income`, 24,1% di antaranya `>50K`
- Nilai kosong tertulis sebagai `?`, bukan NaN:
  - occupation: 1.843
  - workclass: 1.836
  - native.country: 583

![Persentase penghasilan tinggi menurut pendidikan dan umur](images/pendidikan_umur.png)

## 2. Data Cleaning dan Feature Engineering

- Mengubah `?` menjadi NaN, lalu mengisinya dengan kategori `Unknown` di dalam Pipeline. Orang yang pekerjaannya kosong hanya 10,4% yang berpenghasilan tinggi, sedangkan yang terisi 24,9%, jadi kosongnya punya arti.
- Menghapus 24 baris duplikat. Ukuran data bersih: 32.537 baris.
- Memakai `education.num` dan membuang `education`. Isinya sama, tetapi versi angka menyimpan urutan jenjang dalam satu kolom.
- Menyederhanakan `native.country` dari 41 negara menjadi `US` dan `Luar US`, karena 33 negara punya kurang dari 100 orang. Skornya hampir sama dengan memakai semua negara.
- Membuang `fnlwgt` karena merupakan bobot sensus, serta `race` dan `sex` karena diskriminatif untuk penawaran produk bank. F1 turun kurang dari 1 poin.

## 3. Hasil Pembagian Data dan Training Model

Data dibagi dengan stratified split (80:20):

- Data latih: 26.029 baris
- Data uji: 6.508 baris

Metrik utama adalah **precision** kelas `>50K`, karena setiap orang yang salah ditawari adalah biaya pemasaran yang terbuang.

Hasil 5-fold cross-validation di data latih:

| Model | Precision | Recall | F1 | Accuracy |
| :--- | ---: | ---: | ---: | ---: |
| Decision Tree (max_depth=8) | 0,770 | 0,581 | 0,662 | 0,857 |
| Random Forest | 0,768 | 0,627 | 0,690 | 0,864 |
| **XGBoost** | **0,782** | **0,658** | **0,715** | **0,873** |

Hasil XGBoost di data uji: precision 0,771, recall 0,640, F1 0,699, accuracy 0,867.

| | Orang dihubungi | Tepat sasaran | Precision |
| :--- | ---: | ---: | ---: |
| Hubungi semua orang | 6.508 | 1.568 | 0,241 |
| Pakai model | 1.301 | 1.003 | 0,771 |

![Confusion matrix](images/confusion_matrix.png)

## 4. Segmentasi K-Means

Fitur: `age`, `education.num`, dan `hours.per.week`, di-scaling dengan StandardScaler. K=3 dipilih dengan elbow method karena setelah K=3 penurunan inertia melambat dari 24% menjadi 15%.

| Segmen | Jumlah | Umur | education.num | Jam kerja | % >50K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Profesional berpendidikan tinggi | 10.502 | 39,6 | 12,6 | 48,5 | 45,5% |
| Pekerja senior | 8.757 | 54,0 | 8,7 | 37,8 | 23,6% |
| Pekerja muda | 13.278 | 27,7 | 9,0 | 35,8 | 7,5% |

## 5. Kesimpulan

- Dengan XGBoost, 77% orang yang dihubungi bank tepat sasaran, dibanding 24% kalau semua orang dihubungi. Gantinya, 36% orang berpenghasilan tinggi terlewat.
- Segmen profesional berpendidikan tinggi paling layak didahulukan.
- Data berasal dari sensus Amerika Serikat tahun 1994, jadi model perlu dilatih ulang dengan data nasabah bank sendiri sebelum dipakai.

## 6. Contributors

- NIM: 241572010024
- NIM: 241572010008
- NIM: 241572010001
- NIM: 241572010005
