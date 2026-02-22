import logging

logger = logging.getLogger(__name__)

class IncidentDetector:
    def __init__(self):
        self.incidents = []   # list of incidents detected so far
        self.severity_threshold = 4   # behaviors with severity >=4 become incidents

    def update(self, behaviors, frame_idx, video_id, db=None):
        for beh in behaviors:
            if beh['severity'] >= self.severity_threshold:
                incident = {
                    'type': beh['name'],
                    'severity': beh['severity'],
                    'start_frame': beh['start_frame'],
                    'end_frame': beh['end_frame'],
                    'description': f"{beh['name']} detected from frame {beh['start_frame']} to {beh['end_frame']}",
                    'involved_tracks': []   # would need track_id from caller
                }
                self.incidents.append(incident)
                if db:
                    # track_id should be passed from outer loop
                    db.insert_incident(video_id, incident['type'], incident['severity'],
                                       incident['start_frame'], incident['end_frame'],
                                       incident['description'], [])
                logger.info(f"INCIDENT: {incident['type']} at frame {incident['start_frame']}")
        return self.incidents