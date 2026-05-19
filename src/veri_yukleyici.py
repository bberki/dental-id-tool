import os
import sys
import glob
import json

# Proje kök dizinini mutlak yol olarak belirle
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_dir)

from src.engine.dental_preprocessing import DentalImagePreprocessor
from src.engine.dental_feature_extractor import DentalFeatureExtractor
from src.database.dental_database import DentalDatabase
from src.engine.identity_mapper import DentalIdentityMapper

def veritabanini_kur():
    # ÇİFT KAYDI ENGELLEMEK İÇİN: Eski veritabanı varsa önce sil
    db_path = os.path.join(base_dir, "src", "database", "dental_metadata.db")
    faiss_path = os.path.join(base_dir, "src", "database", "dental_vectors.faiss")
    
    if os.path.exists(db_path): os.remove(db_path)
    if os.path.exists(faiss_path): os.remove(faiss_path)

    print("=" * 60)
    print("🚀 YENİ VE TEMİZ VERİTABANI OLUŞTURULUYOR")
    print("=" * 60)
    
    # Modülleri Başlat
    preprocessor = DentalImagePreprocessor()
    extractor = DentalFeatureExtractor(model_type='resnet50', use_gpu=False)
    db = DentalDatabase()
    mapper = DentalIdentityMapper()

    # Resim yollarını mutlak (kesin) olarak belirle
    image_dir = os.path.join(base_dir, "data", "images")
    resim_yollari = glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.png"))

    if not resim_yollari:
        print(f"Hata: {image_dir} klasöründe resim bulunamadı!")
        db.close()
        return

    print(f"Toplam {len(resim_yollari)} orijinal radyografi indeksleniyor...\n")

    islenen = 0
    for path in resim_yollari:
        dosya_adi = os.path.basename(path)
        
        # Gerçek kimliği mapper'dan al (Eğer bulamazsa dosya adını kullan)
        gercek_kimlik = mapper.get_person_by_image(dosya_adi)
        kisi_id = dosya_adi.split('.')[0] if gercek_kimlik == "Bilinmeyen_Grup" else gercek_kimlik

        try:
            processed = preprocessor.preprocess(path)
            feature_vector = extractor.extract_features(processed)
            
            metadata = {
                "original_file": dosya_adi,
                "patient_id": kisi_id
            }
            
            db.add_record(kisi_id, feature_vector, image_path=path, metadata=metadata)
            islenen += 1
            
            if islenen % 50 == 0:
                print(f"   ► {islenen} kayıt eklendi...")

        except Exception as e:
            print(f"Uyarı: {dosya_adi} atlandı. Hata: {e}")

    
    db.close()
    
    print("=" * 60)
    print(f"İŞLEM TAMAM! Toplam {islenen} eşsiz kayıt veritabanına eklendi.")
    print("Kopya veri sorunu çözüldü. Arayüzü başlatabilirsiniz.")
    print("=" * 60)

if __name__ == "__main__":
    veritabanini_kur()