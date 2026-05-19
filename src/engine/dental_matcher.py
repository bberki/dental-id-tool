import numpy as np
from typing import List
from dataclasses import dataclass

@dataclass
class MatchResult:
    rank: int
    person_id: str
    similarity_score: float
    confidence_level: str

class DentalMatcher:
    def __init__(self, threshold: float = 0.70, top_k: int = 5):
        self.threshold = threshold
        self.top_k = top_k

    def normalize_vector(self, vector: np.ndarray) -> np.ndarray:
        """
        L2 Normalizasyon (Kosinüs benzerliği için kritik adım)
        Vektör uzunluğunu 1'e sabitler, eksi/taşan değerleri engeller.
        """
        vector = np.array(vector, dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm

    def evaluate_matches(self, faiss_distances: np.ndarray, faiss_indices: np.ndarray, id_map: dict) -> List[MatchResult]:
        """
        FAISS veritabanından gelen ham arama sonuçlarını (mesafeleri) 
        anlamlı %'lik güven skorlarına ve rapor formatına çevirir.
        """
        results = []
        
        # FAISS sonuçları genellikle 2D matris döner (Örn: [[0.99, 0.85, ...]])
        distances = faiss_distances[0]
        indices = faiss_indices[0]
        
        rank = 1
        for dist, idx in zip(distances, indices):
            if idx == -1:  # FAISS o sırada eşleşecek yeterli kayıt bulamazsa
                continue
                
            # L2 normalize edilmiş vektörlerin Inner Product (İç Çarpım) değeri 
            # doğrudan Kosinüs Benzerliğidir. Max limit ile matematik taşmalarını kırpıyoruz.
            similarity = float(dist)
            similarity = max(0.0, min(1.0, similarity)) 
            
            # Adli Güven Seviyeleri
            if similarity >= 0.95:
                confidence = "VERY_HIGH (KESİN EŞLEŞME)"
            elif similarity >= 0.85:
                confidence = "HIGH (GÜÇLÜ EŞLEŞME)"
            elif similarity >= self.threshold:
                confidence = "MEDIUM (İNCELEME GEREKLİ)"
            else:
                confidence = "LOW (EŞİK ALTINDA)"
                
            # FAISS'in Index numarasını (ID) alıp, gerçek kişinin SHA-256 Hash'ine çeviriyoruz
            person_hash = id_map.get(int(idx), "BILINMEYEN_KIMLIK")
            
            results.append(MatchResult(
                rank=rank,
                person_id=person_hash,
                similarity_score=similarity,
                confidence_level=confidence
            ))
            rank += 1
            
        return results