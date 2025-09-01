# detector.py

import cv2
import mediapipe as mp
import numpy as np
from typing import List, Any, Optional

class HandVectorExtractor:
    """
    Estrae un singolo vettore di coordinate 2D relative al polso per i polpastrelli specificati.
    """
    def __init__(self,
                 static_image_mode: bool = False,
                 max_num_hands: int = 2,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 tip_indices: Optional[List[int]] = None):
        """
        Inizializza il rilevatore di mani di MediaPipe.
        """
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.tip_indices = tip_indices if tip_indices is not None else [4, 12, 20]
        self.max_num_hands = max_num_hands
        self.output_vector_size = self.max_num_hands * len(self.tip_indices) * 2

    def run(self, image: Any) -> np.ndarray:
        """
        Estrae i dati e li restituisce come un singolo vettore NumPy.
        """
        output_vector = np.zeros(self.output_vector_size, dtype=np.float32)
        rgb_frame = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                wrist = hand_landmarks.landmark[0]
                hand_coords = []
                for tip_id in self.tip_indices:
                    lm = hand_landmarks.landmark[tip_id]
                    hand_coords.extend([wrist.x - lm.x, wrist.y - lm.y])

                hand_block_size = len(self.tip_indices) * 2
                start_idx = i * hand_block_size
                end_idx = start_idx + hand_block_size
                output_vector[start_idx:end_idx] = hand_coords

        return output_vector

    def close(self):
        self.hands.close()