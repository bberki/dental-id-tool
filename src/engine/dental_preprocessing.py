"""
Görüntü Ön İşleme Modülü
Dental radyografi görüntülerinin standardizasyonu ve iyileştirilmesi

Gereksinimler:
- FR-1.2.1: Histogram Eşitleme
- FR-1.2.2: Gürültü Azaltma (Gaussian/Median Filtre)
- FR-1.2.3: Kenar Belirginleştirme
- TR-3.4.1-3.4.4: Boyut normalizasyonu, grayscale dönüşüm
"""

import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional
import warnings


class DentalImagePreprocessor:
    """
    Panoramik dental radyografi ön işleme sınıfı
    """
    
    def __init__(self, target_size: Tuple[int, int] = (800, 400)):
        """
        Args:
            target_size: Hedef görüntü boyutu (width, height) piksel cinsinden
                        Standart: 180mm x 100mm → 800x400 piksel
        """
        self.target_size = target_size
        self.min_resolution = (800, 400)
        
    def preprocess(self, image_path: str, apply_enhancement: bool = True) -> np.ndarray:
        """
        Tam ön işleme pipeline'ı
        
        Args:
            image_path: Görüntü dosya yolu
            apply_enhancement: Gelişmiş iyileştirme uygula
            
        Returns:
            İşlenmiş görüntü (numpy array)
        """
        # 1. Görüntü Yükleme
        image = self._load_image(image_path)
        
        # 2. Format Kontrolü
        self._validate_image(image)
        
        # 3. Grayscale Dönüşüm
        if len(image.shape) == 3:
            image = self._convert_to_grayscale(image)
        
        # 4. Boyut Standardizasyonu
        image = self._resize_image(image)
        
        # 5. Gürültü Azaltma
        image = self._reduce_noise(image)
        
        # 6. Histogram Eşitleme
        image = self._equalize_histogram(image)
        
        # 7. Kontrast İyileştirme (opsiyonel)
        if apply_enhancement:
            image = self._enhance_contrast(image)
        
        # 8. Normalizasyon (0-255 aralığı)
        image = self._normalize_pixels(image)
        
        return image
    
    def _load_image(self, image_path: str) -> np.ndarray:
        """Görüntü yükleme"""
        try:
            # OpenCV ile yükle (BGR formatında)
            image = cv2.imread(image_path)
            
            if image is None:
                # PIL ile deneme (DICOM veya özel formatlar için)
                pil_image = Image.open(image_path)
                image = np.array(pil_image)
            
            if image is None:
                raise ValueError("Görüntü yüklenemedi")
                
            return image
            
        except Exception as e:
            raise FileNotFoundError(f"Görüntü dosyası okunamadı: {str(e)}")
    
    def _validate_image(self, image: np.ndarray):
        """
        Görüntü format ve kalite kontrolü
        FR-1.1.1, TR-3.4.4
        """
        h, w = image.shape[:2]
        
        # Minimum çözünürlük kontrolü
        if w < self.min_resolution[0] or h < self.min_resolution[1]:
            warnings.warn(
                f"⚠️  Düşük çözünürlük tespit edildi: {w}x{h}. "
                f"Minimum önerilen: {self.min_resolution[0]}x{self.min_resolution[1]}"
            )
        
        # Aspect ratio kontrolü (panoramik görüntü ~2:1 olmalı)
        aspect_ratio = w / h
        if not (1.5 <= aspect_ratio <= 2.5):
            warnings.warn(
                f"⚠️  Beklenmeyen görüntü oranı: {aspect_ratio:.2f}. "
                "Bu bir panoramik dental radyografi olmayabilir."
            )
    
    def _convert_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Grayscale dönüşüm
        FR-1.1.2, TR-3.4.2
        """
        if len(image.shape) == 3:
            if image.shape[2] == 3:
                # BGR to Gray
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            elif image.shape[2] == 4:
                # BGRA to Gray (alpha kanalını at)
                gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            else:
                gray = image[:, :, 0]  # İlk kanalı al
            
            return gray
        
        return image  # Zaten grayscale
    
    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Boyut standardizasyonu
        FR-1.1.3, TR-3.4.1
        """
        # 180mm x 100mm → 800x400 piksel (yaklaşık 4.4 piksel/mm)
        resized = cv2.resize(
            image, 
            self.target_size, 
            interpolation=cv2.INTER_LANCZOS4  # Yüksek kalite interpolasyon
        )
        
        return resized
    
    def _reduce_noise(self, image: np.ndarray) -> np.ndarray:
        """
        Gürültü azaltma - Gaussian Blur
        FR-1.2.2
        """
        # Hafif Gaussian blur - dental detayları koruyarak gürültü azaltma
        denoised = cv2.GaussianBlur(image, (3, 3), 0)
        
        # Alternatif: Median filter (impulsif gürültü için daha iyi)
        # denoised = cv2.medianBlur(image, 3)
        
        return denoised
    
    def _equalize_histogram(self, image: np.ndarray) -> np.ndarray:
        """
        Histogram eşitleme - Kontrast iyileştirme
        FR-1.2.1
        """
        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # Klasik histogram eşitlemeden daha iyi - yerel kontrast korunur
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        equalized = clahe.apply(image)
        
        return equalized
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Kenar belirginleştirme ve kontrast artırma
        FR-1.2.3
        """
        # Unsharp masking ile kenar belirginleştirme
        gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
        enhanced = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)
        
        return enhanced
    
    def _normalize_pixels(self, image: np.ndarray) -> np.ndarray:
        """
        Piksel değerlerini normalize et
        TR-3.4.3
        """
        # 0-255 aralığına kliple
        normalized = np.clip(image, 0, 255).astype(np.uint8)
        
        return normalized
    
    def preprocess_for_model(self, image: np.ndarray) -> np.ndarray:
        """
        CNN modeli için son hazırlık (0-1 normalizasyon)
        
        Args:
            image: Preprocessed görüntü (0-255)
            
        Returns:
            Model input formatı (0-1, float32)
        """
        # 0-1 aralığına normalize et
        normalized = image.astype(np.float32) / 255.0
        
        # Kanal boyutu ekle (grayscale için)
        if len(normalized.shape) == 2:
            normalized = np.expand_dims(normalized, axis=-1)
        
        # Batch boyutu ekle
        normalized = np.expand_dims(normalized, axis=0)
        
        return normalized
    
    def batch_preprocess(self, image_paths: list) -> list:
        """
        Çoklu görüntü ön işleme
        
        Args:
            image_paths: Görüntü dosya yolları listesi
            
        Returns:
            İşlenmiş görüntüler listesi
        """
        processed_images = []
        
        for idx, path in enumerate(image_paths):
            try:
                print(f"  [{idx+1}/{len(image_paths)}] İşleniyor: {path}")
                processed = self.preprocess(path)
                processed_images.append(processed)
            except Exception as e:
                print(f"  ❌ Hata ({path}): {str(e)}")
                continue
        
        return processed_images


# Test ve Örnek Kullanım
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    print("🔬 Görüntü Ön İşleme Modülü Test Ediliyor...\n")
    
    # Preprocessor oluştur
    preprocessor = DentalImagePreprocessor(target_size=(800, 400))
    
    # Test görüntüsü oluştur (mock)
    print("📷 Mock test görüntüsü oluşturuluyor...")
    test_image = np.random.randint(0, 255, (600, 1200), dtype=np.uint8)
    
    # Gürültü ekle
    noise = np.random.normal(0, 25, test_image.shape)
    noisy_image = np.clip(test_image + noise, 0, 255).astype(np.uint8)
    
    # Görüntüyü kaydet
    cv2.imwrite("test_dental_raw.png", noisy_image)
    
    # Ön işleme uygula
    print("\n🔄 Ön işleme pipeline başlatılıyor...")
    processed = preprocessor.preprocess("test_dental_raw.png")
    
    print(f"\n✅ İşlem tamamlandı!")
    print(f"   Orijinal boyut: {noisy_image.shape}")
    print(f"   İşlenmiş boyut: {processed.shape}")
    print(f"   Veri tipi: {processed.dtype}")
    print(f"   Değer aralığı: [{processed.min()}, {processed.max()}]")
    
    # Model için hazırlık
    model_input = preprocessor.preprocess_for_model(processed)
    print(f"\n🤖 Model input formatı: {model_input.shape}")
    print(f"   Değer aralığı: [{model_input.min():.3f}, {model_input.max():.3f}]")
