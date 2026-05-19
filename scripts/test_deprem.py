import os
import sys
import glob
import cv2
import faiss
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

# src dizinini sisteme tanıtıyoruz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src'))

from engine.dental_preprocessing import DentalImagePreprocessor
from engine.identity_mapper import DentalIdentityMapper

def apply_earthquake_damage(image):
    """
    Röntgenin rastgele %20 ile %40'lık bir kısmını tamamen siyaha boyar.
    Bu işlem kırık bir çeneyi, eksik dişleri veya fiziksel parça kaybını simüle eder.
    """
    damaged_img = image.copy()
    h, w = damaged_img.shape[:2]
    
    # Silinecek kutunun boyutlarını belirle (Resmin dörtte biri ile yarısı arası)
    box_w = np.random.randint(w // 4, w // 2)
    box_h = np.random.randint(h // 3, h)
    
    # Kutunun nerede olacağını rastgele seç
    start_x = np.random.randint(0, w - box_w)
    start_y = np.random.randint(0, h - box_h)
    
    # O bölgeyi tamamen yok et (Siyaha boya)
    cv2.rectangle(damaged_img, (start_x, start_y), (start_x + box_w, start_y + box_h), (0, 0, 0), -1)
    
    return damaged_img

def deprem_senaryosu_testi():
    print("=" * 65)
    print("🚨 AFET SENARYOSU: FİZİKSEL TRAVMA VE PARÇA KAYBI TESTİ 🚨")
    print("=" * 65)
    
    model_path = os.path.join(base_dir, 'models', 'dental_resnet50_finetuned.h5')
    if not os.path.exists(model_path):
        print("❌ Eğitilmiş model bulunamadı!")
        return
        
    print("🧠 Şampiyon Dental-Net Modeli Yükleniyor...")
    model = load_model(model_path)
    preprocessor = DentalImagePreprocessor()
    mapper = DentalIdentityMapper()

    # RAM Üzerinde FAISS Kurulumu
    base_index = faiss.IndexFlatIP(512)
    index = faiss.IndexIDMap(base_index)
    id_to_kisi = {}

    clean_dir = os.path.join(base_dir, 'data', 'images')
    clean_images = glob.glob(os.path.join(clean_dir, '*.jpg')) + glob.glob(os.path.join(clean_dir, '*.png'))

    # 1. Sağlam Kişileri Veritabanına Ekle
    print("🏗️ Kayıp şahıslar için sağlam veritabanı oluşturuluyor...")
    record_id = 1
    test_edilebilir_dosyalar = []
    
    for path in clean_images:
        dosya = os.path.basename(path)
        kisi = mapper.get_person_by_image(dosya)
        if kisi == "Bilinmeyen_Grup": continue

        test_edilebilir_dosyalar.append((path, kisi))

        img = preprocessor.preprocess(path)
        if len(img.shape) == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif len(img.shape)==3 and img.shape[2]==4: img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        img = preprocess_input(np.expand_dims(img.astype(np.float32), 0))
        
        feat = model.predict(img, verbose=0)[0]
        feat = feat / np.linalg.norm(feat)
        
        index.add_with_ids(np.array([feat], dtype=np.float32), np.array([record_id], dtype=np.int64))
        id_to_kisi[record_id] = kisi
        record_id += 1

    # 2. Deprem (Parça Kaybı) Testini Başlat
    print(f"\n🌪️ Toplam {len(test_edilebilir_dosyalar)} röntgen parçalanıyor ve sisteme soruluyor...")

    # GÖRÜNTÜLERİ KAYDETMEK İÇİN YENİ KLASÖR OLUŞTUR (YENİ EKLENDİ)
    hasar_klasoru = os.path.join(base_dir, 'data', 'images_earthquake')
    os.makedirs(hasar_klasoru, exist_ok=True)
    print(f"📸 Hasarlı (Deprem) röntgenleri şuraya kaydediliyor: data/images_earthquake/\n")

    basarili_top1 = 0
    basarili_top5 = 0
    toplam = 0

    for path, hedef_kisi in test_edilebilir_dosyalar:
        # Resmi Oku
        raw_img = cv2.imread(path)
        if raw_img is None: continue
        
        # SİMÜLASYON: Resmin bir kısmını yok et!
        damaged_img = apply_earthquake_damage(raw_img)
        
        # OLUŞTURULAN HASARLI RESMİ BİLGİSAYARA KAYDET (YENİ EKLENDİ)
        hasarli_dosya_adi = f"hasarli_{os.path.basename(path)}"
        cv2.imwrite(os.path.join(hasar_klasoru, hasarli_dosya_adi), damaged_img)

        # Bozuk resmi önişlemden geçir ve modele ver
        # (Preprocessing sınıfı doğrudan array de kabul edecek şekilde tasarlandı)
        gray_damaged = cv2.cvtColor(damaged_img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed_img = clahe.apply(gray_damaged)
        processed_img = cv2.resize(processed_img, (800, 400))
        processed_img = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2RGB)
        
        img_batch = preprocess_input(np.expand_dims(processed_img.astype(np.float32), 0))
        
        feat = model.predict(img_batch, verbose=0)[0]
        feat = feat / np.linalg.norm(feat)

        # FAISS'te Ara
        D, I = index.search(np.array([feat], dtype=np.float32), 5)
        en_yakin_kisiler = [id_to_kisi.get(idx, "") for idx in I[0] if idx != -1]

        if en_yakin_kisiler:
            if en_yakin_kisiler[0] == hedef_kisi: basarili_top1 += 1
            if hedef_kisi in en_yakin_kisiler: basarili_top5 += 1
        toplam += 1

    acc_1 = (basarili_top1 / toplam) * 100 if toplam else 0
    acc_5 = (basarili_top5 / toplam) * 100 if toplam else 0

    print("\n" + "=" * 65)
    print("📊 DEPREM (FİZİKSEL TRAVMA/KAYIP PARÇA) TESTİ SONUÇLARI")
    print("=" * 65)
    print(f"Test Edilen Eksik/Parçalanmış Röntgen Sayısı: {toplam}")
    print(f"Top-1 İsabet Oranı (Direkt Bulma) : %{acc_1:.2f}")
    print(f"Top-5 İsabet Oranı (Listede Bulma): %{acc_5:.2f}")
    print("=" * 65)
    print("💡 Not: Modelimiz 'Kumlama' (Noise) üzerine eğitilmişti. \nBu test, sistemin daha önce hiç görmediği 'Fiziksel Parça Kaybı' \ndurumunda bile geriye kalan dişlerden kimlik tespiti yapıp \nyapamayacağını ölçmektedir.")

if __name__ == "__main__":
    deprem_senaryosu_testi()