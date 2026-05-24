import os
import queue
import json
import logging
from flask import Flask, Response, render_template, request, jsonify
from flask_cors import CORS

log = logging.getLogger("WebServer")

# Configure Flask app pointing to our templates folder
template_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'templates'))
app = Flask("EyeRehabServer", template_folder=template_dir)
CORS(app)

# Global thread-safe queue for real-time gaze data streaming
gaze_queue = queue.Queue(maxsize=5)

# Thread-safe game states shared with the main pipeline
active_game_state = {
    'mode': 'none',            # 'none', 'cat_mouse', 'draw', 'coloring', 'blink'
    'calibration_trigger': False,
    'calibration_point_record': False,
    'draw_template': 'circle',
    'draw_state': 'stop',      # 'start', 'stop'
    'active_color_fill': False,
    'pending_event': None,     # 'GAME_STARTED', 'GAME_ENDED', 'CALIBRATION_STARTED', etc.
    
    # Clinical rehab configurations
    'rehab_profile': 'corner_to_center', # 'corner_to_center', 'rainbow', 'bouncing_ball', 'spiral'
    'rehab_speed': 1.0,
    'rehab_size': 20.0,
    'rehab_complexity': 'normal',  # 'easy', 'normal', 'hard'
    
    # Blink rhythm configurations
    'blink_profile': 'single' # 'single', 'double', 'rhythm', 'speed'
}

@app.route('/')
def index():
    """Serves the main cyber-glassmorphic game platform dashboard."""
    return render_template('index.html')

def event_generator():
    """
    Server-Sent Events (SSE) generator.
    Streams real-time gaze coordinates, blink triggers, and game metrics to the browser.
    """
    while True:
        try:
            # Block until the main thread pushes a new tracking frame packet
            packet = gaze_queue.get(timeout=2.0)
            yield f"data: {json.dumps(packet)}\n\n"
        except queue.Empty:
            # Keep-alive heartbeat to prevent browser timeout on idle
            yield "data: {\"type\": \"heartbeat\"}\n\n"

@app.route('/stream')
def stream():
    """Real-time SSE data stream endpoint."""
    return Response(event_generator(), mimetype="text/event-stream")

@app.route('/api/control', methods=['POST'])
def control():
    """
    Handles control commands from the browser frontend.
    """
    data = request.json or {}
    action = data.get('action')
    
    if action == 'calibrate':
        active_game_state['calibration_trigger'] = True
        return jsonify({'status': 'ok', 'message': 'Calibration active'})
        
    elif action == 'record_point':
        active_game_state['calibration_point_record'] = True
        return jsonify({'status': 'ok', 'message': 'Point recorded'})
        
    elif action == 'select_game':
        game_name = data.get('game', 'none')
        active_game_state['mode'] = game_name
        return jsonify({'status': 'ok', 'active_game': game_name})
        
    elif action == 'select_template':
        tpl_name = data.get('template', 'circle')
        active_game_state['draw_template'] = tpl_name
        return jsonify({'status': 'ok', 'template': tpl_name})

    elif action == 'draw_control':
        state = data.get('state', 'stop') # 'start' or 'stop'
        active_game_state['draw_state'] = state
        return jsonify({'status': 'ok', 'draw_state': state})

    elif action == 'game_event':
        event_name = data.get('event')
        active_game_state['pending_event'] = event_name
        return jsonify({'status': 'ok', 'received_event': event_name})

    elif action == 'rehab_config':
        active_game_state['rehab_profile'] = data.get('profile', 'corner_to_center')
        active_game_state['rehab_speed'] = float(data.get('speed', 1.0))
        active_game_state['rehab_size'] = float(data.get('size', 20.0))
        active_game_state['rehab_complexity'] = data.get('complexity', 'normal')
        return jsonify({
            'status': 'ok', 
            'profile': active_game_state['rehab_profile'],
            'speed': active_game_state['rehab_speed'],
            'size': active_game_state['rehab_size'],
            'complexity': active_game_state['rehab_complexity']
        })

    elif action == 'blink_config':
        active_game_state['blink_profile'] = data.get('profile', 'single')
        return jsonify({
            'status': 'ok',
            'profile': active_game_state['blink_profile']
        })

    return jsonify({'status': 'error', 'message': 'Invalid action'})

def run_server(port=5000):
    """Launches the Flask web server thread."""
    # Disable flask logging to keep stdout clean
    import sys
    cli = sys.modules.get('flask.cli')
    if cli:
        cli.show_server_banner = lambda *x: None
    logging.getLogger('werkzeug').setLevel(logging.ERROR)

    log.info(f"Launching eye-rehab web console at: http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
