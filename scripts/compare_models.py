import os
import sys
import glob
import cv2
import faiss
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

# src dizinini sisteme tanıtıyoruz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src'))

from engine.dental_preprocessing import DentalImagePreprocessor
from engine.identity_mapper import DentalIdentityMapper

def test_model(model_name, model_path):
    print(f"⏳ [{model_name}] test ediliyor. Lütfen bekleyin...")
    
    if not os.path.exists(model_path):
        print(f"❌ Hata: {model_path} bulunamadı!")
        return 0.0, 0.0
        
    model = load_model(model_path)
    preprocessor = DentalImagePreprocessor()
    mapper = DentalIdentityMapper()

    # RAM Üzerinde Geçici FAISS Arama Motoru Kur (Kendi db'ni bozmamak için)
    base_index = faiss.IndexFlatIP(512)
    index = faiss.IndexIDMap(base_index)
    id_to_kisi = {}

    # ---------------------------------------------------------
    # FAZ 1: Temiz Görüntüleri FAISS'e Ekle (Ground Truth)
    # ---------------------------------------------------------
    clean_dir = os.path.join(base_dir, 'data', 'images')
    clean_images = glob.glob(os.path.join(clean_dir, '*.jpg')) + glob.glob(os.path.join(clean_dir, '*.png'))

    record_id = 1
    for path in clean_images:
        dosya = os.path.basename(path)
        kisi = mapper.get_person_by_image(dosya)
        if kisi == "Bilinmeyen_Grup": 
            continue

        # Yapay Zeka Ön İşleme
        img = preprocessor.preprocess(path)
        if len(img.shape) == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif len(img.shape)==3 and img.shape[2]==4: img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        img = preprocess_input(np.expand_dims(img.astype(np.float32), 0))
        
        # Vektör Çıkarımı
        feat = model.predict(img, verbose=0)[0]
        feat = feat / np.linalg.norm(feat) # L2 Normalizasyon (ÖNEMLİ)
        
        vec = np.array([feat], dtype=np.float32)
        index.add_with_ids(vec, np.array([record_id], dtype=np.int64))
        id_to_kisi[record_id] = kisi
        record_id += 1

    # ---------------------------------------------------------
    # FAZ 2: Afet Senaryosunu (Bozuk Resimleri) Sorgula
    # ---------------------------------------------------------
    aug_csv = os.path.join(base_dir, 'data', 'cogaltilmis_eslestirme.csv')
    df_aug = pd.read_csv(aug_csv, header=None, names=['Kimlik', 'Dosya'])
    aug_map = dict(zip(df_aug['Dosya'], df_aug['Kimlik']))

    aug_dir = os.path.join(base_dir, 'data', 'images_augmented')
    aug_images = glob.glob(os.path.join(aug_dir, '*_aug_*.jpg'))

    basarili_top1 = 0
    basarili_top5 = 0
    toplam = 0

    for path in aug_images:
        dosya_adi = os.path.splitext(os.path.basename(path))[0]
        hedef_kisi = str(aug_map.get(dosya_adi, ""))
        if not hedef_kisi or hedef_kisi == "Bilinmeyen_Grup": 
            continue

        img = preprocessor.preprocess(path)
        if len(img.shape) == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif len(img.shape)==3 and img.shape[2]==4: img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        img = preprocess_input(np.expand_dims(img.astype(np.float32), 0))
        
        feat = model.predict(img, verbose=0)[0]
        feat = feat / np.linalg.norm(feat)
        vec = np.array([feat], dtype=np.float32)

        # FAISS'te Ara
        D, I = index.search(vec, 5)
        en_yakin_kisiler = [id_to_kisi.get(idx, "") for idx in I[0] if idx != -1]

        if en_yakin_kisiler:
            if en_yakin_kisiler[0] == hedef_kisi: basarili_top1 += 1
            if hedef_kisi in en_yakin_kisiler: basarili_top5 += 1
        toplam += 1

    acc_1 = (basarili_top1 / toplam) * 100 if toplam else 0
    acc_5 = (basarili_top5 / toplam) * 100 if toplam else 0
    return acc_1, acc_5

def sampiyonlar_ligi():
    print("=" * 65)
    print("🥊 YAPAY ZEKA MODELLERİ KARŞILAŞTIRMA ARENASI 🥊")
    print("=" * 65)
    
    models_dir = os.path.join(base_dir, 'models')
    base_path = os.path.join(models_dir, 'dental_resnet50_base.h5')
    finetune_path = os.path.join(models_dir, 'dental_resnet50_finetuned.h5')
    
    # Base Model Testi
    base_t1, base_t5 = test_model("Eski Model (Standart ResNet50)", base_path)
    
    # Yeni Model Testi
    fine_t1, fine_t5 = test_model("Yeni Model (Eğitilmiş Dental-Net)", finetune_path)
    
    # Sonuç Raporu
    print("\n" + "=" * 65)
    print(f"{'METRİK (Zorlu Şartlar)':<25} | {'ESKİ MODEL':<15} | {'YENİ DENTAL-NET':<15}")
    print("-" * 65)
    
    fark_t1 = fine_t1 - base_t1
    fark_t5 = fine_t5 - base_t5
    
    print(f"{'Top-1 İsabet Oranı':<25} | %{base_t1:<14.2f} | %{fine_t1:.2f} ({'+' if fark_t1>0 else ''}{fark_t1:.2f})")
    print(f"{'Top-5 İsabet Oranı':<25} | %{base_t5:<14.2f} | %{fine_t5:.2f} ({'+' if fark_t5>0 else ''}{fark_t5:.2f})")
    print("=" * 65)
    
    if fark_t1 > 0:
        print(f"🎉 TEBRİKLER! Eğittiğiniz model eski modele göre %{fark_t1:.2f} DAHA BAŞARILI!")
        print("Bu tabloyu akademik projenizde veya sunumunuzda 'Başarım Artışı' olarak kesinlikle kullanmalısınız.")
    else:
        print("Model gelişimi stabil. Daha fazla epoch veya veri ile eğitim desteklenebilir.")

if __name__ == "__main__":
    sampiyonlar_ligi()