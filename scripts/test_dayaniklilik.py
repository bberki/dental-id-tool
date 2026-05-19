import os
import sys
import glob
import pandas as pd

# src dizinini sisteme tanıtıyoruz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src'))

from engine.dental_preprocessing import DentalImagePreprocessor
from engine.dental_feature_extractor import DentalFeatureExtractor
from database.dental_database import DentalDatabase

def dayaniklilik_testi():
    print("=" * 60)
    print("🌪️ AFET VE KÖTÜ KOŞUL DAYANIKLILIK TESTİ BAŞLATILIYOR")
    print("=" * 60)

    # Bileşenleri yükle (Arama işlemi orijinal veri tabanında yapılacak)
    preprocessor = DentalImagePreprocessor()
    extractor = DentalFeatureExtractor(model_type='resnet50', use_gpu=False)
    db = DentalDatabase()

    # Çoğaltılmış (bozuk/sentetik) resimleri bul
    aug_dir = os.path.join(base_dir, "data", "images_augmented")
    aug_images = glob.glob(os.path.join(aug_dir, "*_aug_*.jpg"))

    if not aug_images:
        print("❌ Çoğaltılmış resim bulunamadı. Önce veri_cogaltici.py çalıştırın.")
        db.close()
        return

    print(f"🔍 Toplam {len(aug_images)} sentetik/deforme röntgen test ediliyor...\n")

    # Yeni CSV haritasını oku (Hangi bozuk resim kimin?)
    csv_yolu = os.path.join(base_dir, "data", "cogaltilmis_eslestirme.csv")
    try:
        df = pd.read_csv(csv_yolu, header=None, names=["Kimlik", "Dosya"])
        harita = dict(zip(df["Dosya"], df["Kimlik"]))
    except Exception as e:
        print(f"❌ CSV okuma hatası: {e}")
        db.close()
        return

    basarili_top1 = 0
    basarili_top5 = 0
    toplam_test = 0

    print("-" * 60)
    for path in aug_images:
        dosya_adi = os.path.splitext(os.path.basename(path))[0]
        gercek_kimlik = str(harita.get(dosya_adi, ""))

        if not gercek_kimlik or gercek_kimlik == "Bilinmeyen_Grup":
            continue
            
        toplam_test += 1

        # Biyometrik Arama İşlemi (Bozuk resmi, temiz DB'de arıyoruz)
        processed = preprocessor.preprocess(path)
        feat = extractor.extract_features(processed)
        distances, indices, id_map = db.search(feat, top_k=5)

        en_yakin_adaylar = [id_map.get(int(idx), "") for idx in indices[0] if idx != -1]
        hedef_hash = db._hash_id(gercek_kimlik)

        # Başarı kontrolü
        if len(en_yakin_adaylar) > 0 and en_yakin_adaylar[0] == hedef_hash:
            basarili_top1 += 1
            durum = "✅ TOP-1 (Kusursuz)"
        elif hedef_hash in en_yakin_adaylar:
            basarili_top5 += 1
            durum = "✅ TOP-5 (Listede Bulundu)"
        else:
            durum = "❌ BULAMADI"
            
        # Sadece hata yapanları veya her 10 resimde 1 tanesini ekrana basalım (konsol dolmasın)
        if toplam_test % 10 == 0 or durum == "❌ BULAMADI":
            print(f"• Test: {dosya_adi} -> {durum}")

    # Raporlama
    if toplam_test > 0:
        top1_acc = (basarili_top1 / toplam_test) * 100
        top5_acc = ((basarili_top1 + basarili_top5) / toplam_test) * 100

        print("\n" + "=" * 60)
        print("📊 DAYANIKLILIK (ROBUSTNESS) TESTİ SONUÇLARI")
        print("=" * 60)
        print(f"Test Senaryosu: Veritabanındaki temiz röntgenler, kasıtlı olarak")
        print(f"bozulmuş (Kumlu, Karanlık, Eğik) yeni röntgenlerle arandı.")
        print("-" * 60)
        print(f"Test Edilen Zorlu Röntgen Sayısı: {toplam_test}")
        print(f"Top-1 Doğruluk (Nokta Atışı Bulma): %{top1_acc:.2f}")
        print(f"Top-5 Doğruluk (İlk 5 Aday İçinde Bulma): %{top5_acc:.2f}")
        print("=" * 60)
    else:
        print("❌ Test edilebilir etiketli veri bulunamadı.")

    db.close()

if __name__ == "__main__":
    dayaniklilik_testi()