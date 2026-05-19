import os
import sys
import cv2
import numpy as np
import pandas as pd
import glob

# src dizinini sisteme tanıtıyoruz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src'))

from engine.identity_mapper import DentalIdentityMapper

def apply_augmentations(image):
    """Bir röntgen görüntüsünden gelişmiş ve dereceli varyasyonlar üretir"""
    h, w = image.shape[:2]
    augmented_images = []

    # 1. Geometrik ve Işık Varyasyonları
    M1 = cv2.getRotationMatrix2D((w/2, h/2), 4, 1.0)
    rotated_img = cv2.warpAffine(image, M1, (w, h), borderMode=cv2.BORDER_REPLICATE)
    bright_img = cv2.convertScaleAbs(rotated_img, alpha=1.1, beta=15)
    augmented_images.append(("rot_bright", bright_img))

    M2 = cv2.getRotationMatrix2D((w/2, h/2), -4, 1.0)
    rotated_img2 = cv2.warpAffine(image, M2, (w, h), borderMode=cv2.BORDER_REPLICATE)
    dark_img = cv2.convertScaleAbs(rotated_img2, alpha=0.9, beta=-10)
    augmented_images.append(("rot_dark", dark_img))

    # 2. PROGRESSIVE NOISE (Giderek Artan Kumlama - Curriculum Learning)
    # Tıbbi X-Ray standartlarına uygun: Çok Hafif (2), Hafif (5) ve Orta (10) kumlama
    noise_levels = [("noise_low", 2), ("noise_med", 5), ("noise_high", 10)]
    
    for label, intensity in noise_levels:
        noise = np.random.normal(0, intensity, image.shape).astype(np.uint8)
        noisy_img = cv2.add(image, noise)
        augmented_images.append((label, noisy_img))

    return augmented_images

def sentetik_veri_Uret():
    print("=" * 60)
    print("🧬 TIBBİ VERİ ÇOĞALTMA (DATA AUGMENTATION) BAŞLATILIYOR")
    print("=" * 60)

    # Dizinleri ayarla
    image_dir = os.path.join(base_dir, "data", "images")
    output_dir = os.path.join(base_dir, "data", "images_augmented")
    os.makedirs(output_dir, exist_ok=True)

    # Mevcut kimlik haritasını yükle
    mapper = DentalIdentityMapper()
    
    # Tüm resimleri bul
    resim_yollari = glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.png"))
    
    if not resim_yollari:
        print("❌ Orjinal resimler bulunamadı.")
        return

    print(f"🔍 Toplam {len(resim_yollari)} orijinal röntgen bulundu.")
    print("⏳ Her bir resimden 3 sentetik kopya üretiliyor...\n")

    yeni_harita_verileri = []
    basarili_islem = 0

    for path in resim_yollari:
        dosya_adi = os.path.basename(path)
        kisi_id = mapper.get_person_by_image(dosya_adi)
        
        # Sadece kimliğini bildiğimiz resimleri çoğaltalım ki testte işe yarasın
        if kisi_id == "Bilinmeyen_Grup":
            continue

        # Resmi oku
        img = cv2.imread(path)
        if img is None:
            continue

        # 1. Orijinal resmi de yeni klasöre ve yeni haritaya ekle
        cv2.imwrite(os.path.join(output_dir, dosya_adi), img)
        yeni_harita_verileri.append({"Kimlik": kisi_id, "Dosya": os.path.splitext(dosya_adi)[0]})

        # 2. Sentetik (Augmented) resimleri üret
        sentetik_resimler = apply_augmentations(img)
        
        orijinal_kod = os.path.splitext(dosya_adi)[0]
        
        for aug_type, aug_img in sentetik_resimler:
            yeni_dosya_adi = f"{orijinal_kod}_aug_{aug_type}.jpg"
            cv2.imwrite(os.path.join(output_dir, yeni_dosya_adi), aug_img)
            
            # Etiketlemeyi yap: "Bu yeni kopya da şu kişiye aittir"
            yeni_harita_verileri.append({
                "Kimlik": kisi_id, 
                "Dosya": os.path.splitext(yeni_dosya_adi)[0]
            })
            
        basarili_islem += 1

    # Yeni haritayı CSV olarak kaydet
    yeni_csv_yolu = os.path.join(base_dir, "data", "cogaltilmis_eslestirme.csv")
    df = pd.DataFrame(yeni_harita_verileri)
    df.to_csv(yeni_csv_yolu, index=False, header=False)

    print("-" * 60)
    print(f"✅ İŞLEM TAMAMLANDI!")
    print(f"• İşlenen Orijinal Röntgen: {basarili_islem}")
    print(f"• Üretilen Toplam Sentetik Dosya: {basarili_islem * 3}")
    print(f"• Çoğaltılmış Görüntüler Klasörü: data/images_augmented/")
    print(f"• Yeni Kimlik Haritası (Etiketler): data/cogaltilmis_eslestirme.csv")
    print("=" * 60)

if __name__ == "__main__":
    sentetik_veri_Uret()