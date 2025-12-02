
"""Module de détection d'objets pour vidéos avec YOLOv8"""

import cv2
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm

class VideoDetector:
    """
    Classe pour détecter des objets dans des vidéos avec YOLO
    
    Exemple d'utilisation:
        detector = VideoDetector(
            model_path="best_model.pt",
            class_names=['car', 'truck', 'pedestrian', 'bicyclist', 'light'],
            conf_threshold=0.3
        )
        
        stats = detector.process_video(
            input_video_path="input.mp4",
            output_video_path="output.mp4",
            show_stats=True
        )
        
        print(f"Total détections: {stats['total_detections']}")
    """
    
    def __init__(self, model_path, class_names, conf_threshold=0.3):
        """Initialise le détecteur"""
        self.model = YOLO(str(model_path))
        self.class_names = class_names
        self.conf_threshold = conf_threshold
        
        # Couleurs RGB pour chaque classe
        self.colors = {
            0: (255, 0, 0),
            1: (0, 0, 255),
            2: (0, 255, 0),
            3: (255, 255, 0),
            4: (255, 165, 0)
        }
    
    def process_frame(self, frame):
        """Traite une seule frame"""
        results = self.model.predict(frame, conf=self.conf_threshold, verbose=False)[0]
        annotated_frame = frame.copy()
        detections = []
        
        if len(results.boxes) > 0:
            boxes = results.boxes
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls = int(box.cls.cpu().numpy()[0])
                conf = float(box.conf.cpu().numpy()[0])
                
                detections.append({
                    'class': self.class_names[cls],
                    'class_id': cls,
                    'confidence': conf,
                    'bbox': [x1, y1, x2, y2]
                })
                
                color = self.colors.get(cls, (255, 255, 255))
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                
                label = f"{self.class_names[cls]} {conf:.2f}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated_frame, (x1, y1 - 20), (x1 + w, y1), color, -1)
                cv2.putText(annotated_frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return annotated_frame, detections
    
    def process_video(self, input_video_path, output_video_path, 
                     show_stats=True, frame_skip=1):
        """Traite une vidéo complète"""
        cap = cv2.VideoCapture(str(input_video_path))
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        
        stats = {
            'total_frames': total_frames,
            'processed_frames': 0,
            'total_detections': 0,
            'class_counts': {cls: 0 for cls in self.class_names}
        }
        
        frame_count = 0
        pbar = tqdm(total=total_frames, desc="Processing video")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_skip == 0:
                annotated_frame, detections = self.process_frame(frame)
                
                stats['processed_frames'] += 1
                stats['total_detections'] += len(detections)
                
                for det in detections:
                    stats['class_counts'][det['class']] += 1
                
                if show_stats:
                    stats_text = f"Frame: {frame_count}/{total_frames} | Objects: {len(detections)}"
                    cv2.putText(annotated_frame, stats_text, (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                out.write(annotated_frame)
            else:
                out.write(frame)
            
            frame_count += 1
            pbar.update(1)
        
        cap.release()
        out.release()
        pbar.close()
        
        return stats

if __name__ == "__main__":
    # Exemple d'utilisation
    detector = VideoDetector(
        model_path="best_model.pt",
        class_names=['car', 'truck', 'pedestrian', 'bicyclist', 'light'],
        conf_threshold=0.3
    )
    
    print("VideoDetector prêt!")
    print("Usage: stats = detector.process_video('input.mp4', 'output.mp4')")
