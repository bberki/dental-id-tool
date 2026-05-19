# **Dental Biyometrik Kimlik Tespit Sistemi (Dental-Net)**

Bu proje, adli tıp birimleri ve afet kurbanlarının kimliklendirilmesi (DVI \- Disaster Victim Identification) süreçleri için tasarlanmış, derin öğrenme tabanlı bir biyometrik eşleştirme ve kimlik doğrulama sistemidir. Panoramik dental radyografileri kullanarak, kimliği belirsiz şahısların veritabanındaki mevcut kayıtlarla yüksek isabet oranında eşleştirilmesini sağlar.

## **Proje Özeti**

Geleneksel dental kimlik tespiti, uzmanların manuel incelemesine dayanan, zaman alıcı ve hataya açık bir süreçtir. Bu proje, Convolutional Neural Network (CNN) mimarilerini ve yüksek performanslı vektör arama algoritmalarını birleştirerek bu süreci otomatize etmektedir.

Önceden eğitilmiş ResNet50 modeli, projeye özgü veri çoğaltma (Curriculum Learning) teknikleriyle diş anatomisi üzerine yeniden eğitilmiş (Fine-Tuning) ve çevresel/fiziksel bozulmalara (kumlama, rotasyon, kısmi parça kaybı) karşı yüksek direnç kazandırılmıştır.

## **Temel Özellikler**

* **Gelişmiş Özellik Çıkarımı:** Diş ve çene anatomisine özel olarak eğitilmiş Dental-Net (Fine-Tuned ResNet50) mimarisi.  
* **Milisaniyelik Sorgulama:** Facebook AI Similarity Search (FAISS) entegrasyonu ile binlerce kayıt arasında anında vektörel eşleştirme.  
* **Açıklanabilir Yapay Zeka (XAI):** Grad-CAM aktivasyon haritaları sayesinde, modelin eşleştirme yaparken radyografinin hangi bölgelerine (dolgu, implant, kök yapısı) odaklandığının görselleştirilmesi.  
* **Afet Senaryolarına Karşı Direnç:** Gürültü (Noise) ve fiziksel travma/kısmi kayıp (Occlusion) simülasyonlarından başarıyla geçmiş dayanıklı (robust) altyapı.  
* **Etkileşimli Arayüz:** Kullanıcı dostu, canlı görsel doğrulamaya imkan tanıyan Gradio tabanlı web arayüzü.

## **Performans ve Başarım Metrikleri**

Proje kapsamında, temel alınan standart ResNet50 modeli ile bu proje için özel olarak eğitilen Dental-Net modeli, zorlu koşullar altında (kasıtlı kumlama, karanlıklaştırma ve rotasyon) teste tabi tutulmuştur.

| **Metrik (Zorlu Şartlar Altında)** | **Temel Model (Base ResNet50)** | **Eğitilmiş Model (Dental-Net)** | **Başarım Artışı** |

| **Top-1 İsabet Oranı** (Nokta Atışı) | %34.51 | **%83.90** | \+ %49.39 |

| **Top-5 İsabet Oranı** (Listede Bulma) | %45.61 | **%100.00** | \+ %54.39 |

**Not:** Top-5 eşleşmede elde edilen %100'lük başarı oranı, adli tıp uzmanlarının binlerce dosyayı incelemek yerine sadece yapay zekanın sunduğu 5 adaya odaklanarak kesin sonuca ulaşabileceğini kanıtlamaktadır.

## **Sistem Mimarisi**

1. **Ön İşleme (Preprocessing):** Görüntülerin standart boyuta getirilmesi ve CLAHE (Contrast Limited Adaptive Histogram Equalization) ile kemik/diş sınırlarının belirginleştirilmesi.  
2. **Vektörel Çıkarım (Feature Extraction):** Radyografinin Dental-Net modelinden geçirilerek 512 boyutlu biyometrik vektöre (Embedding) dönüştürülmesi.  
3. **İndeksleme ve Arama (Indexing & Search):** Çıkarılan L2-normalize edilmiş vektörlerin, FAISS (IndexFlatIP) veritabanında Kosinüs Benzerliği (Cosine Similarity) metoduyla aranması.  
4. **Sonuç ve Raporlama:** Eşleşen kayıtların, benzerlik skorları ve Grad-CAM ısı haritaları ile birlikte arayüze sunulması.

## **Kurulum ve Kullanım**

Sistemi kendi yerel bilgisayarınızda veya sunucunuzda çalıştırmak için aşağıdaki adımları izleyiniz:

### **Gereksinimler**

Sistemin çalışması için Python 3.8 veya üzeri bir sürüm önerilmektedir.

\# Proje deposunu klonlayın  
git clone \[https://github.com/bberki/dental-id-tool.git\](https://github.com/bberki/dental-id-tool.git)  
cd dental-id-tool

\# Gerekli kütüphaneleri yükleyin  
pip install \-r requirements.txt

### **1\. Veritabanının Oluşturulması**

Analiz edilecek orijinal radyografileri data/images/ dizinine yerleştirin ve vektör veritabanını oluşturmak için aşağıdaki komutu çalıştırın:

python src/veri\_yukleyici.py

*Bu işlem, verileri işleyecek ve src/database/ klasöründe SQLite ile FAISS indeks dosyalarını oluşturacaktır.*

### **2\. Arayüzün Başlatılması**

Sistemi kullanmak ve yeni radyografileri test etmek için Gradio web sunucusunu başlatın:

python src/gradio\_app.py

*Uygulama başarıyla başlatıldığında, tarayıcınız üzerinden http://127.0.0.1:7860 adresinden panele erişebilirsiniz.*

### **3\. Bilimsel Test ve Simülasyonlar (Opsiyonel)**

Modelin afet senaryolarındaki başarısını test etmek isterseniz:

\# Veri çoğaltma (Augmentation) işlemini başlatır  
python scripts/veri\_cogaltici.py

\# Fiziksel kayıp/parçalanma (Deprem) simülasyonunu test eder  
python scripts/test\_deprem.py

\# Çevresel bozulma (Robustness) simülasyonunu test eder  
python scripts/test\_dayaniklilik.py

## **Dizin Yapısı**

dental-id-tool/  
├── data/                       \# Ham ve işlenmiş veri setleri  
├── models/                     \# Eğitilmiş Derin Öğrenme Modelleri (.h5)  
├── poster\_grafikleri/          \# Analiz ve başarım grafikleri çıktıları  
├── scripts/                    \# Test, veri çoğaltma ve eğitim betikleri  
│   ├── kiyasla\_modeller.py  
│   ├── poster\_grafik\_olusturucu.py  
│   ├── test\_deprem.py  
│   └── train\_model.py  
└── src/                        \# Ana kaynak kod (Core)  
    ├── api/                    \# (Opsiyonel) REST API servisleri  
    ├── database/               \# FAISS ve SQLite veritabanı modülleri  
    ├── engine/                 \# Yapay zeka ve ön işleme motorları  
    ├── gradio\_app.py           \# Kullanıcı etkileşim arayüzü  
    └── veri\_yukleyici.py       \# Veritabanı başlatıcı modül

## **Yasal Uyarı ve Etik Beyan**

Bu proje akademik ve araştırma amaçlı geliştirilmiştir. Proje içerisinde kullanılan medikal veriler (radyografiler) test amaçlı anonimleştirilmiş olup, hastaların gerçek kimlik bilgilerini teşkil etmemektedir. Bu sistem bir tanı (diagnostik) veya nihai adli hüküm aracı olarak değil, uzman hekim ve adli birimlere yardımcı bir "Karar Destek Sistemi" (Decision Support System) olarak kullanılmak üzere tasarlanmıştır.