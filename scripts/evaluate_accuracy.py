import os
import sys

# src dizinini sisteme mutlak (absolute) yolla tanıtıyoruz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src'))

from engine.identity_mapper import DentalIdentityMapper
from engine.dental_preprocessing import DentalImagePreprocessor
from engine.dental_feature_extractor import DentalFeatureExtractor
from database.dental_database import DentalDatabase

def sistem_dogruluk_testi():
    print("=" * 60)
    print("🎯 AUTOMATED BIOMETRIC ACCURACY EVALUATION (SİSTEM BAŞARIM TESTİ)")
    print("=" * 60)

    # 1. Bileşenleri Yükle
    mapper = DentalIdentityMapper()
    preprocessor = DentalImagePreprocessor()
    extractor = DentalFeatureExtractor(model_type='resnet50', use_gpu=False)
    db = DentalDatabase()

    ikiz_sahibi_kisiler = mapper.get_all_multi_image_patients()
    
    if not ikiz_sahibi_kisiler:
        print("⚠️ Test için aynı kişiye ait birden fazla resim bulunamadı.")
        db.close()
        return

    print(f"\n🔍 Test edilebilir çoklu resme sahip hasta sayısı: {len(ikiz_sahibi_kisiler)}")
    
    toplam_sorgu = 0
    basarili_top1 = 0
    basarili_top5 = 0

    IMAGE_DIR = os.path.join(base_dir, "data", "images")

    # 2. Simülasyon
    print("-" * 60)
    for kisi, resimler in ikiz_sahibi_kisiler.items():
        if len(resimler) < 2:
            continue
            
        sorgu_kod = resimler[0]
        
        # Gerçek dosya yolunu türet (Örn: im014 -> 14.jpg veya im014.jpg)
        sayisal_id = "".join(filter(str.isdigit, sorgu_kod))
        if sayisal_id:
            sorgu_dosya_yolu = os.path.join(IMAGE_DIR, f"{int(sayisal_id)}.jpg")
        else:
            sorgu_dosya_yolu = os.path.join(IMAGE_DIR, f"{sorgu_kod}.jpg")
            
        if not os.path.exists(sorgu_dosya_yolu):
            print(f"⚠️ Atlandı (Fiziksel Dosya Yok): {os.path.basename(sorgu_dosya_yolu)}")
            continue
            
        toplam_sorgu += 1
        
        # Biyometrik Arama İşlemi
        processed = preprocessor.preprocess(sorgu_dosya_yolu)
        feat = extractor.extract_features(processed)
        distances, indices, id_map = db.search(feat, top_k=5)
        
        en_yakin_adaylar = [id_map.get(int(idx), "") for idx in indices[0] if idx != -1]
        hedef_hash = db._hash_id(kisi)
        
        # Metrik Hesaplama
        if len(en_yakin_adaylar) > 0 and en_yakin_adaylar[0] == hedef_hash:
            basarili_top1 += 1
            durum = "✅ TOP-1 BAŞARILI"
        elif hedef_hash in en_yakin_adaylar:
            basarili_top5 += 1
            durum = "✅ TOP-5 BAŞARILI"
        else:
            durum = "❌ BULUNAMADI"
            
        print(f"• Hasta: {kisi} | Sorgu: {os.path.basename(sorgu_dosya_yolu)} -> {durum}")

    # 3. İstatistiksel Raporlama
    if toplam_sorgu > 0:
        top1_acc = (basarili_top1 / toplam_sorgu) * 100
        top5_acc = ((basarili_top1 + basarili_top5) / toplam_sorgu) * 100
        
        print("\n" + "=" * 60)
        print("📊 SİSTEM DOĞRULUK (ACCURACY) RAPORU")
        print("=" * 60)
        print(f"Toplam Gerçekleştirilen Sorgu: {toplam_sorgu}")
        print(f"Top-1 Doğruluk (Nokta Atışı): %{top1_acc:.2f}")
        print(f"Top-5 Doğruluk (İlk 5 Adayda): %{top5_acc:.2f}")
        print("=" * 60)
    else:
        print("❌ Eşleştirilebilir fiziksel resim bulunamadı.")
        
    db.close()

if __name__ == "__main__":
    sistem_dogruluk_testi()