import os
import sys
import cv2
import glob
import numpy as np

# Proje kök dizinini ve src klasörünü sisteme tanıtıyoruz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src'))

from engine.dental_preprocessing import DentalImagePreprocessor

def isolate_radiopaque_standalone(image: np.ndarray) -> np.ndarray:
    """
    Sadece radyoopak (beyaz/parlak) yapıları vurgular, karanlık alanları siler.
    Ana sisteme eklemeden önce test etmek için tasarlanmış bağımsız fonksiyondur.
    """
    # Otsu işleminin çalışması için görüntünün tek kanallı (Grayscale) olduğundan emin ol
    if len(image.shape) == 3:
        gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_img = image.copy()

    # Otsu eşikleme (Parlaklık eşiğini otomatik bulur)
    _, binary_mask = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Maskenin kenarlarını hafifçe genişlet ve yumuşat (İnce detaylar kaybolmasın diye)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    expanded_mask = cv2.dilate(binary_mask, kernel, iterations=2)
    smooth_mask = cv2.GaussianBlur(expanded_mask, (9, 9), 0)
    
    # Orijinal resmi bu maske ile çarp
    mask_float = smooth_mask.astype(np.float32) / 255.0
    isolated_image = (gray_img.astype(np.float32) * mask_float).astype(np.uint8)
    
    return isolated_image

def test_et():
    print("=" * 60)
    print("🦷 OTSU MASKELEME (RADYOOPAK DOKU İZOLASYONU) TESTİ")
    print("=" * 60)

    preprocessor = DentalImagePreprocessor()

    # Test Görüntüsünü Seç
    image_dir = os.path.join(base_dir, "data", "images")
    test_images = glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.png"))
    
    if not test_images:
        print("❌ Hata: data/images klasöründe resim bulunamadı.")
        return
        
    img_path = test_images[0] # Test için ilk resmi alıyoruz
    print(f"📷 İşlenen Görüntü: {os.path.basename(img_path)}")

    # 1. Mevcut (Standart) Ön İşleme
    processed_img = preprocessor.preprocess(img_path)
    
    # 2. Yeni Geliştirdiğimiz Otsu Maskeleme
    otsu_img = isolate_radiopaque_standalone(processed_img)

    # 3. Görselleri Yan Yana Birleştirmek İçin Hazırla
    # Ekran çıktısı için her iki resmi de 3 kanallı (RGB formatına) sahte olarak çevirelim
    if len(processed_img.shape) == 2:
        processed_rgb = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2RGB)
    else:
        processed_rgb = processed_img
        
    otsu_rgb = cv2.cvtColor(otsu_img, cv2.COLOR_GRAY2RGB)

    # Yan Yana Birleştir (Hconcat)
    yan_yana = cv2.hconcat([processed_rgb, otsu_rgb])
    
    # 4. Sonucu Kaydet
    output_dir = os.path.join(base_dir, 'poster_grafikleri')
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, 'test_otsu_sonuc.jpg')
    
    # Araya ayırıcı beyaz bir çizgi çekelim (İsteğe bağlı, daha güzel görünür)
    h, w, _ = yan_yana.shape
    cv2.line(yan_yana, (w//2, 0), (w//2, h), (255, 255, 255), 5)
    
    cv2.imwrite(output_path, yan_yana)
    
    print(f"✅ İŞLEM TAMAM!")
    print(f"Sonuç kaydedildi: {output_path}")
    print("Sol taraf: Eski Sistem (Arka plan karanlık ama orada)")
    print("Sağ taraf: Yeni Sistem (Sadece dişler/kemikler havada süzülüyor)")
    print("=" * 60)

if __name__ == "__main__":
    test_et()