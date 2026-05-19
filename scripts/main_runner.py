import os
import glob
import re
import pandas as pd
import numpy as np

# Mevcut modülleri içe aktarıyoruz
from dental_preprocessing import DentalImagePreprocessor
from dental_feature_extractor import DentalFeatureExtractor
from dental_matcher import DentalMatcher
from dental_database import DentalDatabase

def csv_haritasini_yukle(csv_yolu):
    """
    CSV dosyasındaki imXXX kodları ile gerçek insan isimlerini/ID'lerini eşleştirir.
    """
    harita = {}
    if not os.path.exists(csv_yolu):
        print(f"⚠️ Uyarı: {csv_yolu} bulunamadı. ID'ler dosya adından üretilecek.")
        return harita
    
    try:
        # CSV dosyasını oku
        df = pd.read_csv(csv_yolu, header=None)
        for _, row in df.iterrows():
            raw_text = str(row[0])
            im_id = str(row[1]).strip()
            
            # Düzenli ifade ile temiz ID/İsim kısmını ayıklıyoruz
            clean_name = re.sub(r"[\[\]'\\n\s\"]", "", raw_text)
            clean_name = clean_name.replace(",", "").strip()
            
            if im_id and clean_name:
                harita[im_id] = clean_name
    except Exception as e:
        print(f"⚠️ CSV okuma hatası: {e}")
    return harita

def projeyi_ayaga_kaldir():
    # 1. Yollar ve Yapılandırma
    IMAGE_DIR = "../data/images"  # Görüntülerin olduğu klasör
    CSV_PATH = "../data/anonim_eslestirme.xlsx - Sayfa1.csv"
    DB_PATH = "dental_features.db"
    
    config = {
        'model_type': 'resnet50',
        'threshold': 0.70,
        'top_k': 3
    }
    
    # 2. Modülleri Başlat
    print("=" * 70)
    print("🦷 DENTAL KİMLİK TESPİT SİSTEMİ BAŞLATILIYOR")
    print("=" * 70)
    
    preprocessor = DentalImagePreprocessor()
    extractor = DentalFeatureExtractor(model_type=config['model_type'], use_gpu=False)
    matcher = DentalMatcher(threshold=config['threshold'], top_k=config['top_k'])
    db = DentalDatabase(DB_PATH)
    
    # CSV'deki gerçek kimlik eşleştirmelerini yükle
    kimlik_haritasi = csv_haritasini_yukle(CSV_PATH)
    
    # 3. Veritabanını Gerçek Görüntülerle Doldurma (İndeksleme)
    stats = db.get_database_statistics()
    if stats['total_records'] == 0:
        print("\n📝 Veritabanı boş. Gerçek röntgenler taranıyor ve indeksleniyor...")
        
        # Klasördeki tüm .jpg ve .png dosyalarını bul
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']
        resim_yollari = []
        for ext in image_extensions:
            resim_yollari.extend(glob.glob(os.path.join(IMAGE_DIR, ext)))
            
        if not resim_yollari:
            print(f"❌ Hata: {IMAGE_DIR} klasöründe hiç röntgen görüntüsü bulunamadı!")
            return
            
        print(f"🔍 Toplam {len(resim_yollari)} röntgen dosyası bulundu. İşleniyor...")
        
        basarili_kayit = 0
        for idx, path in enumerate(resim_yollari, 1):
            try:
                dosya_adi = os.path.basename(path)
                sadece_ad, _ = os.path.splitext(dosya_adi)
                
                # Resim isminden imXXX formatını türetmeye çalışıyoruz (Örn: 1.jpg -> im001)
                if sadece_ad.isdigit():
                    numara = int(sadece_ad)
                    im_kod = f"im{numara:03d}"
                else:
                    im_kod = sadece_ad
                
                # CSV haritasından gerçek ismi bul, yoksa kod adını kullan
                person_id = kimlik_haritasi.get(im_kod, kimlik_haritasi.get(f"{im_kod}-01", sadece_ad))
                
                # Ön işleme ve Özellik çıkarımı
                processed_img = preprocessor.preprocess(path)
                feature_vector = extractor.extract_features(processed_img)
                
                # Veritabanına kaydet (Modül içeride SHA-256 ile hash'ler)
                db.add_record(
                    person_id=person_id,
                    feature_vector=feature_vector,
                    image_path=path,
                    metadata={"original_filename": dosya_adi, "indexed_index": idx}
                )
                basarili_kayit += 1
                
                if idx % 10 == 0 or idx == len(resim_yollari):
                    print(f"   进度: [%{int(idx/len(resim_yollari)*100)}] {idx}/{len(resim_yollari)} resim işlendi.")
                    
            except Exception as e:
                print(f"   ⚠️ Atlandı ({os.path.basename(path)}): {e}")
                
        print(f"\n✅ İndeksleme tamamlandı. {basarili_kayit} kayıt başarıyla veritabanına eklendi.")
    else:
        print(f"\n🗄️ Veritabanı hazır. Mevcut kayıt sayısı: {stats['total_records']}")

    # 4. pipeline Testi (Kimlik Tespiti Simülasyonu)
    print("\n" + "=" * 70)
    print("🔍 ÖRNEK KİMLİK TESPİTİ TESTİ RUNTIME")
    print("=" * 70)
    
    # Test için klasördeki ilk geçerli resmi seçelim
    test_resimleri = glob.glob(os.path.join(IMAGE_DIR, "*.jpg")) + glob.glob(os.path.join(IMAGE_DIR, "*.png"))
    if not test_resimleri:
        print("Sorgu testi için klasörde resim bulunamadı.")
        return
        
    sorgu_resmi = test_resimleri[0]
    print(f"📁 Sorgulanan Röntgen: {os.path.basename(sorgu_resmi)}")
    
    # Adım A: Ön İşleme
    processed_query = preprocessor.preprocess(sorgu_resmi)
    # Adım B: Özellik Çıkarımı
    query_vector = extractor.extract_features(processed_query)
    # Adım C: Veritabanı Vektör Matrisini Yükle
    db_matrix, person_hashes = db.get_all_feature_vectors()
    
    # Adım D: Kosinüs Benzerliği Eşleştirmesi
    if len(db_matrix) > 0:
        matches = matcher.find_matches(
            query_vector=query_vector,
            database_vectors=db_matrix,
            person_ids=person_hashes
        )
        
        print("\n📊 EN YAKIN EŞLEŞEN ADAYLAR (TOP-K):")
        for match in matches:
            print(f"  Rank {match.rank}: [Hash ID: {match.person_id[:12]}...] "
                  f"| Benzerlik Skoru: %{match.similarity_score*100:.2f} "
                  f"| Güven Seviyesi: {match.confidence_level.upper()}")
            
        # Doğruluk kontrolü
        if matches[0].similarity_score >= config['threshold']:
            print("\n✅ SİSTEM SONUCU: Yüksek güvenilirlikte eşleşme doğrulandı!")
        else:
            print("\n⚠️ SİSTEM SONUCU: Benzerlik eşik altında kaldı, manuel uzman incelemesi gerekli.")
    else:
        print("❌ Hata: Veritabanında eşleştirme yapılacak vektör bulunamadı.")
        
    db.close()

if __name__ == "__main__":
    projeyi_ayaga_kaldir()