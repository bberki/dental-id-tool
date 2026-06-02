import os
import sys
import cv2
import glob
import numpy as np
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.applications.resnet50 import preprocess_input

# Proje kök dizinini sisteme tanıtıyoruz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src'))

from engine.dental_preprocessing import DentalImagePreprocessor

def isolate_radiopaque(image: np.ndarray) -> np.ndarray:
    """Otsu ile arka planı siyaha boyar, sadece diş/kemik kalır."""
    gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    _, binary_mask = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    expanded_mask = cv2.dilate(binary_mask, kernel, iterations=2)
    smooth_mask = cv2.GaussianBlur(expanded_mask, (9, 9), 0)
    
    mask_float = smooth_mask.astype(np.float32) / 255.0
    return (gray_img.astype(np.float32) * mask_float).astype(np.uint8)

def generate_scorecam(model, img_rgb, max_channels=32):
    """Sadece verilen resme (Otsu uygulanmış) bakarak Score-CAM Isı haritası çıkarır."""
    img_batch = np.expand_dims(img_rgb, axis=0)
    img_preprocessed = preprocess_input(img_batch.astype(np.float32))
    
    last_conv_layer = model.get_layer('conv5_block3_out')
    cam_model = Model(inputs=model.inputs, outputs=[last_conv_layer.output, model.output])
    conv_outputs, _ = cam_model.predict(img_preprocessed, verbose=0)
    conv_outputs = conv_outputs[0]
    
    channel_means = np.mean(conv_outputs, axis=(0, 1))
    top_channel_indices = np.argsort(channel_means)[-max_channels:]
    
    masked_images = []
    for i in top_channel_indices:
        smap = conv_outputs[:, :, i]
        smap = cv2.resize(smap, (img_rgb.shape[1], img_rgb.shape[0]))
        smap_min, smap_max = smap.min(), smap.max()
        if smap_max - smap_min > 1e-5:
            smap = (smap - smap_min) / (smap_max - smap_min)
        else:
            smap = np.zeros_like(smap)
        masked_img = img_preprocessed[0] * smap[..., np.newaxis]
        masked_images.append(masked_img)
        
    masked_images = np.array(masked_images)
    
    scores = []
    batch_size = 8
    for i in range(0, max_channels, batch_size):
        batch = masked_images[i:i+batch_size]
        preds = model.predict(batch, verbose=0)
        batch_scores = np.sum(np.square(preds), axis=1) 
        scores.extend(batch_scores)
        
    scores = np.array(scores)
    scores = np.exp(scores - np.max(scores)) / np.sum(np.exp(scores - np.max(scores)))
    
    heatmap = np.zeros_like(conv_outputs[:, :, 0])
    for idx, c_idx in enumerate(top_channel_indices):
        heatmap += scores[idx] * conv_outputs[:, :, c_idx]
        
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) != 0:
        heatmap = heatmap / np.max(heatmap)
        
    heatmap_resized = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]))
    heatmap_rgb = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_rgb, cv2.COLORMAP_JET)
    
    # Isı haritasını Otsu uygulanmış RGB resmin üzerine giydir
    return cv2.addWeighted(img_rgb, 0.6, heatmap_colored, 0.4, 0)

def main():
    print("=" * 65)
    print("🚀 NİHAİ XAI TESTİ: OTSU MASKELEME + SCORE-CAM BİRLEŞİMİ")
    print("=" * 65)
    
    model_path = os.path.join(base_dir, 'models', 'dental_resnet50_finetuned.h5')
    if not os.path.exists(model_path):
        print("❌ Eğitilmiş model bulunamadı!")
        return
        
    print("🧠 Şampiyon Model Yükleniyor...")
    model = load_model(model_path)
    preprocessor = DentalImagePreprocessor()
    
    image_dir = os.path.join(base_dir, "data", "images")
    test_images = glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.png"))
    img_path = test_images[0]
    print(f"📷 İşlenen Görüntü: {os.path.basename(img_path)}")
    
    # 1. Standart Ön İşleme (Sadece CLAHE vb.)
    processed_img = preprocessor.preprocess(img_path)
    processed_rgb = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2RGB) if len(processed_img.shape) == 2 else processed_img
    
    # 2. YENİ: Otsu Maskeleme (Arka planı sil)
    otsu_img = isolate_radiopaque(processed_img)
    otsu_rgb = cv2.cvtColor(otsu_img, cv2.COLOR_GRAY2RGB)
    
    # 3. YENİ: Temizlenmiş Resim Üzerinden Score-CAM Üret
    print("🔍 Temizlenmiş görüntü model tarafından inceleniyor (Score-CAM)...")
    scorecam_img = generate_scorecam(model, otsu_rgb, max_channels=32)
    
    # 4. Görselleri 3'lü Panel Olarak Birleştir
    h, w, _ = processed_rgb.shape
    
    # Ayırıcı beyaz çizgiler (5 piksel)
    ayirici = np.ones((h, 5, 3), dtype=np.uint8) * 255
    
    # Yan Yana: [1. Orijinal] | [2. Otsu] | [3. Otsu Üzeri Score-CAM]
    uc_lu_panel = cv2.hconcat([processed_rgb, ayirici, otsu_rgb, ayirici, scorecam_img])
    
    # Yazı Ekleme (Başlıklar)
    cv2.putText(uc_lu_panel, "1. Standart CLAHE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(uc_lu_panel, "2. Otsu (Arka Plan Silindi)", (w + 15, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(uc_lu_panel, "3. Nihai YZ Odagi (Score-CAM)", (2*w + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    output_dir = os.path.join(base_dir, 'poster_grafikleri')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'test_nihai_xai.jpg')
    cv2.imwrite(output_path, uc_lu_panel)
    
    print(f"\n✅ İŞLEM TAMAM! Kusursuz XAI kanıtınız şuraya kaydedildi: \n{output_path}")
    print("=" * 65)

if __name__ == "__main__":
    main()