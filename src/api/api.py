import os
import tempfile
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import numpy as np

# YENİ MİMARİYE UYGUN İÇE AKTARMALAR (engine ve database klasörlerinden)
from engine.dental_preprocessing import DentalImagePreprocessor
from engine.dental_feature_extractor import DentalFeatureExtractor
from engine.dental_matcher import DentalMatcher
from database.dental_database import DentalDatabase

app = FastAPI(
    title="🦷 Dental Kimlik Tespiti API",
    description="Yapay Zeka Destekli Adli Bilişim ve Biyometrik Eşleştirme Sunucusu",
    version="1.0.0"
)

config = {'model_type': 'resnet50', 'threshold': 0.70, 'top_k': 3}

print("⚙️ API Sunucusu: Yapay Zeka Modelleri Yükleniyor...")
preprocessor = DentalImagePreprocessor()
extractor = DentalFeatureExtractor(model_type=config['model_type'], use_gpu=False)
matcher = DentalMatcher(threshold=config['threshold'], top_k=config['top_k'])

@app.get("/")
def root():
    return {"mesaj": "Dental Kimlik Tespiti API Çalışıyor. /docs adresinden arayüze ulaşabilirsiniz."}

@app.get("/istatistikler")
def get_stats():
    """Veritabanı durumunu döndürür"""
    # Yeni yapıda DentalDatabase() kendi yolunu otomatik bulur
    db = DentalDatabase()
    stats = db.get_database_statistics()
    db.close()
    return stats

@app.post("/kimlik-tespiti")
async def kimlik_tespiti_yap(file: UploadFile = File(...)):
    """
    Dışarıdan gelen bir röntgen görüntüsünü alır, analiz eder ve eşleşen kimlikleri JSON olarak döner.
    """
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.JPG', '.PNG')):
        raise HTTPException(status_code=400, detail="Sadece PNG veya JPG dosyaları desteklenir.")
    
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    content = await file.read()
    temp_file.write(content)
    temp_file.close()
    
    try:
        db = DentalDatabase()
        
        # 1. Görüntüyü İşle ve Vektör Çıkar
        processed_img = preprocessor.preprocess(temp_file.name)
        feature_vector = extractor.extract_features(processed_img)
        
        # 2. FAISS Vektör Motorunda Milisaniyelik Arama Yap (YENİ SİSTEM)
        distances, indices, id_map = db.search(feature_vector, top_k=config['top_k'])
        
        if len(id_map) == 0:
            db.close()
            return {"hata": "Veritabanı boş, karşılaştırma yapılamadı."}
            
        # 3. Sonuçları Değerlendir ve L2 Normalize Skorları Al
        matches = matcher.evaluate_matches(distances, indices, id_map)
        
        sonuclar = []
        for m in matches:
            sonuclar.append({
                "sira": m.rank,
                "kimlik_hash": m.person_id,
                "benzerlik_orani": round(float(m.similarity_score) * 100, 2), # Artık %0 - %100 arası!
                "guven_seviyesi": m.confidence_level
            })
            
        durum = "BASARILI" if matches[0].similarity_score >= config['threshold'] else "ESIK_ALTINDA"
        
        db.close()
        
        return JSONResponse(content={
            "durum": durum,
            "orijinal_dosya": file.filename,
            "eslesmeler": sonuclar
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Geçici dosyayı temizle
        if os.path.exists(temp_file.name):
            os.remove(temp_file.name)