import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
import glob

# Proje kök dizinini ve src klasörünü sisteme tanıtıyoruz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src'))

from engine.dental_preprocessing import DentalImagePreprocessor
from engine.dental_feature_extractor import DentalFeatureExtractor

# Çıktı klasörünü oluştur
output_dir = os.path.join(base_dir, 'poster_grafikleri', 'yontem_adimlari')
os.makedirs(output_dir, exist_ok=True)

# Matplotlib ayarları (Akademik format)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 10, 'font.family': 'sans-serif'})

def adimlari_gorsellestir():
    print("=" * 60)
    print("📸 YÖNTEM ADIMLARI GÖRSELLEŞTİRİCİSİ BAŞLATILDI")
    print("=" * 60)

    # Motorları yükle
    preprocessor = DentalImagePreprocessor()
    extractor = DentalFeatureExtractor(model_type='resnet50', use_gpu=False)

    # Test için ilk resmi al
    image_dir = os.path.join(base_dir, "data", "images")
    test_images = glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.png"))
    
    if not test_images:
        print("❌ Test edilecek görüntü bulunamadı!")
        return
        
    img_path = test_images[0]
    print(f"İşlenen Görüntü: {os.path.basename(img_path)}")

    # ---------------------------------------------------------
    # ADIM 1 & 2: ÖN İŞLEME VE İYİLEŞTİRME (Grayscale, Resize, Blur, CLAHE)
    # ---------------------------------------------------------
    raw_img = cv2.imread(img_path)
    raw_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB) # Ekranda düzgün görünmesi için

    # 1. Grayscale Dönüşüm
    gray_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
    
    # 2. Boyut Standardizasyonu (800x400)
    resized_img = cv2.resize(gray_img, (800, 400), interpolation=cv2.INTER_LANCZOS4)
    
    # 3. Gürültü Azaltma (Gaussian Blur)
    blurred_img = cv2.GaussianBlur(resized_img, (3, 3), 0)
    
    # 4. Kontrast İyileştirme (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_img = clahe.apply(blurred_img)

    # Ön İşleme Grafiği Çiz
    fig, axs = plt.subplots(2, 2, figsize=(12, 6))
    fig.suptitle('Adım 1 & 2: Görüntü Ön İşleme ve Anatomik İyileştirme', fontweight='bold', fontsize=14)
    
    axs[0, 0].imshow(raw_rgb)
    axs[0, 0].set_title('A. Orijinal Ham Röntgen')
    axs[0, 0].axis('off')
    
    axs[0, 1].imshow(gray_img, cmap='gray')
    axs[0, 1].set_title('B. Tek Kanala Düşürme (Grayscale)')
    axs[0, 1].axis('off')
    
    axs[1, 0].imshow(blurred_img, cmap='gray')
    axs[1, 0].set_title('C. Boyutlama (800x400) ve Gürültü Filtresi')
    axs[1, 0].axis('off')
    
    axs[1, 1].imshow(enhanced_img, cmap='gray')
    axs[1, 1].set_title('D. CLAHE Algoritması (Kök ve Dolgu Belirginleştirme)')
    axs[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Adim_1_2_On_Isleme.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Ön işleme tablosu kaydedildi.")

    # ---------------------------------------------------------
    # ADIM 3: ÖZELLİK ÇIKARIMI (512 Boyutlu Vektör ve Grad-CAM)
    # ---------------------------------------------------------
    # Modeli beslemek için 3 kanallı hale getir
    processed_rgb = cv2.cvtColor(enhanced_img, cv2.COLOR_GRAY2RGB)
    
    # Grad-CAM Isı Haritası
    gradcam_img = extractor.generate_gradcam(processed_rgb)
    
    # Vektörü Çıkar
    feature_vector = extractor.extract_features(processed_rgb)
    
    fig2 = plt.figure(figsize=(12, 6))
    fig2.suptitle('Adım 3: Derin Öğrenme ile Biyometrik Özellik Çıkarımı', fontweight='bold', fontsize=14)
    
    # Üst Kısım: Grad-CAM
    ax1 = plt.subplot(2, 1, 1)
    ax1.imshow(cv2.cvtColor(gradcam_img, cv2.COLOR_BGR2RGB))
    ax1.set_title('Dental-Net Odaklanma Haritası (Grad-CAM XAI)')
    ax1.axis('off')
    
    # Alt Kısım: 512 Boyutlu Vektörün Barkod (Heatmap) Görselleştirmesi
    ax2 = plt.subplot(2, 1, 2)
    # Vektörü 1D'den 2D'ye (Örn: 8x64 boyutunda) yeniden şekillendir ki barkod gibi görünsün
    vector_2d = feature_vector.reshape(8, 64)
    cax = ax2.imshow(vector_2d, cmap='viridis', aspect='auto')
    ax2.set_title('512-Boyutlu Soyut Biyometrik Vektör (Yapay Zeka Çıktısı)')
    ax2.axis('off')
    fig2.colorbar(cax, ax=ax2, orientation='horizontal', fraction=0.05, pad=0.1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Adim_3_Ozellik_Cikarimi.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Vektör ve Grad-CAM tablosu kaydedildi.")

    # ---------------------------------------------------------
    # ADIM 4: UZAKLIK / BENZERLİK ÖLÇÜMÜ (L2 Norm & Cosine Sim)
    # ---------------------------------------------------------
    # Kosinüs benzerliği formülünü görsel olarak anlatan eğitici bir infografik
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    ax3.axis('off')
    
    # Vektör 1 ve 2'yi Normalize Et
    norm_vector = feature_vector / np.linalg.norm(feature_vector)
    
    text_content = (
        "Adım 4: Kosinüs Benzerliği ve L2 Normalizasyon\n\n"
        "1. L2 Normalizasyon:\n"
        "Her bir 512 boyutlu vektörün büyüklüğü 1'e eşitlenecek şekilde ölçeklenir.\n"
        "Formül: v_norm = v / ||v||_2\n\n"
        "2. Kosinüs Benzerliği (Cosine Similarity):\n"
        "İki normalize edilmiş vektörün arasındaki açının kosinüs değeri hesaplanır (İç Çarpım).\n"
        "Formül: Benzerlik = A • B\n\n"
        "Değerlendirme:\n"
        "Skor 1.0'a ne kadar yakınsa, iki diş radyografisinin aynı kişiye ait olma ihtimali o kadar yüksektir.\n"
        f"Örnek Kendi Kendisiyle Benzerliği: {np.dot(norm_vector, norm_vector):.4f} (%100)"
    )
    
    ax3.text(0.05, 0.5, text_content, fontsize=12, va='center', ha='left', 
             bbox=dict(facecolor='#f1f2f6', edgecolor='#2f3640', boxstyle='round,pad=1'))
    
    plt.title("Uzaklık ve Benzerlik Ölçüm Metodolojisi", fontweight='bold', fontsize=14)
    plt.savefig(os.path.join(output_dir, 'Adim_4_Kosinus_Benzerligi.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Benzerlik metodolojisi tablosu kaydedildi.")
    
    print("\n🎉 Tüm grafikler başarıyla oluşturuldu!")
    print("Klasör: poster_grafikleri/yontem_adimlari/")

if __name__ == "__main__":
    adimlari_gorsellestir()