import os
import sys
import cv2
import glob

# Proje kök dizinini sisteme tanıtıyoruz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src'))

from engine.dental_preprocessing import DentalImagePreprocessor
from engine.dental_feature_extractor import DentalFeatureExtractor

def sadece_gradcam_testi():
    print("=" * 60)
    print("🔍 YENİ MODEL GRAD-CAM (ISI HARİTASI) TESTİ")
    print("=" * 60)

    # Motorları Yükle 
    # (Güncellediğimiz kod sayesinde otomatik olarak 'finetuned' model yüklenecek)
    preprocessor = DentalImagePreprocessor()
    extractor = DentalFeatureExtractor(model_type='resnet50', use_gpu=False)

    # data/images klasöründen rastgele/ilk resmi seç
    image_dir = os.path.join(base_dir, "data", "images")
    test_images = glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.png"))
    
    if not test_images:
        print("❌ Test edilecek görüntü bulunamadı!")
        return
        
    img_path = test_images[0] # İsterseniz buraya manuel olarak spesifik bir resim yolu da verebilirsiniz
    print(f"📷 Seçilen Görüntü: {os.path.basename(img_path)}")

    # 1. Ön İşleme Uygula (CLAHE vb.)
    processed_img = preprocessor.preprocess(img_path)
    
    # Grad-CAM için 3 kanallı (RGB) yapıya çevir
    if len(processed_img.shape) == 2:
        processed_rgb = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2RGB)
    else:
        processed_rgb = processed_img

    # 2. Grad-CAM Üret
    print("🧠 Yeni model üzerinden Isı Haritası üretiliyor (Lütfen bekleyin)...")
    gradcam_img = extractor.generate_gradcam(processed_rgb)

    # 3. Sonucu Kaydet
    output_dir = os.path.join(base_dir, 'poster_grafikleri')
    os.makedirs(output_dir, exist_ok=True)
    
    # Orijinal ve GradCAM yan yana kaydetmek için birleştir (Yan Yana Görsel)
    # Boyutları eşitle
    h, w = processed_rgb.shape[:2]
    gradcam_img = cv2.resize(gradcam_img, (w, h))
    
    # Yatay olarak birleştir (Hconcat)
    yan_yana = cv2.hconcat([processed_rgb, gradcam_img])
    
    output_path = os.path.join(output_dir, 'test_gradcam_sonuc.jpg')
    cv2.imwrite(output_path, yan_yana)
    
    print(f"✅ İŞLEM TAMAM!")
    print(f"Sol tarafta orijinal ön işlenmiş halini, sağ tarafta ise yapay zekanın nereye odaklandığını görebilirsiniz.")
    print(f"Dosya şuraya kaydedildi: {output_path}")
    print("=" * 60)

if __name__ == "__main__":
    sadece_gradcam_testi()