
#!/usr/bin/env python3
"""Script d'exemple pour l'inférence vidéo avec YOLOv8"""

import argparse
from pathlib import Path
from video_detector import VideoDetector

def main():
    parser = argparse.ArgumentParser(description="Détection d'objets sur vidéo avec YOLOv8")
    parser.add_argument('--input', type=str, required=True,
                       help="Chemin vers la vidéo d'entrée")
    parser.add_argument('--output', type=str, required=True,
                       help="Chemin vers la vidéo de sortie")
    parser.add_argument('--model', type=str, default='best_model.pt',
                       help='Chemin vers le modèle YOLO')
    parser.add_argument('--conf', type=float, default=0.3,
                       help='Seuil de confiance (0-1)')
    parser.add_argument('--skip', type=int, default=1,
                       help='Traiter 1 frame sur N (1=toutes les frames)')
    parser.add_argument('--no-stats', action='store_true',
                       help='Ne pas afficher les statistiques sur la vidéo')
    
    args = parser.parse_args()
    
    # Classes du modèle
    classes = ['car', 'truck', 'pedestrian', 'bicyclist', 'light']
    
    # Créer le détecteur
    print(f"📥 Chargement du modèle: {args.model}")
    detector = VideoDetector(
        model_path=args.model,
        class_names=classes,
        conf_threshold=args.conf
    )
    
    print(f"\n🎬 Traitement de la vidéo: {args.input}")
    print(f"📊 Paramètres:")
    print(f"  - Seuil de confiance: {args.conf}")
    print(f"  - Frame skip: {args.skip}")
    print(f"  - Statistiques: {'Non' if args.no_stats else 'Oui'}")
    print()
    
    # Traiter la vidéo
    stats = detector.process_video(
        input_video_path=args.input,
        output_video_path=args.output,
        show_stats=not args.no_stats,
        frame_skip=args.skip
    )
    
    # Afficher les statistiques
    print("\n✅ Traitement terminé!")
    print(f"\n📈 Statistiques:")
    print(f"  Total frames: {stats['total_frames']}")
    print(f"  Frames traitées: {stats['processed_frames']}")
    print(f"  Total détections: {stats['total_detections']}")
    print(f"\n🏷️ Détections par classe:")
    for cls, count in stats['class_counts'].items():
        print(f"    {cls}: {count}")
    print(f"\n💾 Vidéo sauvegardée: {args.output}")

if __name__ == '__main__':
    main()
