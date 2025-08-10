from flask import Flask, render_template, request, jsonify, session, redirect
from openai import OpenAI
import json
from datetime import datetime
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Debug: Check what API key is loaded
api_key_from_env = os.getenv('OPENAI_API_KEY')
print(f"DEBUG: API key from .env: {api_key_from_env[:15] if api_key_from_env else 'None'}...")

app = Flask(__name__)
app.secret_key = 'your-secure-secret-key-2024'  # Change this to a secure secret key

# Configure OpenAI client
openai_client = OpenAI(api_key=api_key_from_env)

# Error handlers for AJAX requests
@app.errorhandler(404)
def not_found_error(error):
    # Handle favicon requests and other 404s gracefully
    if request.path == '/favicon.ico':
        return '', 204  # No content response for favicon
    if request.is_json or request.path.startswith('/save') or request.path.startswith('/generate'):
        return jsonify({'success': False, 'error': 'Endpoint not found'}), 404
    return redirect('/')  # Redirect to home page instead of using missing 404.html

@app.errorhandler(500)
def internal_error(error):
    if request.is_json or request.path.startswith('/save') or request.path.startswith('/generate'):
        return jsonify({'success': False, 'error': 'Internal server error'}), 500
    return jsonify({'success': False, 'error': 'Internal server error'}), 500

@app.errorhandler(Exception)
def handle_exception(e):
    if request.is_json or request.path.startswith('/save') or request.path.startswith('/generate'):
        return jsonify({'success': False, 'error': str(e)}), 500
    # For non-AJAX requests, let Flask handle it normally
    raise e

def initialize_session():
    """Initialize comprehensive medical session"""
    try:
        if 'patient_data' not in session:
            print("Initializing new patient session")
            session['patient_data'] = {
                'registration': {},           # Step 1: Patient registration
                'vitals': {},                # Step 2: Vital signs
                'follow_up_questions': {},   # Step 3: LLM-generated follow-up
                'complaints': {},            # Step 4: Open-ended complaints
                'complaint_analysis': {},    # Step 5: LLM complaint analysis
                'diagnosis': {},             # Step 6: Final ICD diagnosis
                'session_id': datetime.now().isoformat(),
                'step_completed': 0,
                'created_at': datetime.now().isoformat(),
                'data_timestamps': {},       # Track when each step's data was last modified
                'llm_timestamps': {}         # Track when LLM responses were generated
            }
        else:
            print("Using existing patient session")
    except Exception as e:
        print(f"Error in initialize_session: {str(e)}")
        session['patient_data'] = {
            'registration': {},
            'vitals': {},
            'follow_up_questions': {},
            'complaints': {},
            'complaint_analysis': {},
            'diagnosis': {},
            'session_id': datetime.now().isoformat(),
            'step_completed': 0,
            'created_at': datetime.now().isoformat(),
            'data_timestamps': {},
            'llm_timestamps': {}
        }

def validate_session_step(required_step):
    """Validate if user has completed required steps"""
    try:
        if 'patient_data' not in session:
            print(f"Session validation failed: no patient_data in session")
            return False
        result = session['patient_data'].get('step_completed', 0) >= required_step
        print(f"Session validation for step {required_step}: {result} (current step: {session['patient_data'].get('step_completed', 0)})")
        return result
    except Exception as e:
        print(f"Error in validate_session_step: {str(e)}")
        return False

def needs_llm_regeneration(step_number):
    """Check if LLM regeneration is needed based on data changes"""
    if 'patient_data' not in session:
        return True
    
    data_timestamps = session['patient_data'].get('data_timestamps', {})
    llm_timestamps = session['patient_data'].get('llm_timestamps', {})
    
    # Always regenerate if no LLM response exists for this step
    if step_number not in llm_timestamps:
        return True
    
    llm_time = llm_timestamps.get(step_number)
    
    # Check if any prerequisite step data has changed since LLM response was generated
    prerequisite_steps = {
        3: [1, 2],          # Step 3 depends on registration and vitals
        4: [1, 2, 3],       # Step 4 depends on registration, vitals, and follow-up
        5: [1, 2, 3, 4],    # Step 5 depends on all previous steps
        6: [1, 2, 3, 4, 5]  # Step 6 depends on all previous steps
    }
    
    for prereq_step in prerequisite_steps.get(step_number, []):
        if prereq_step in data_timestamps:
            data_time = data_timestamps[prereq_step]
            if data_time > llm_time:
                print(f"LLM regeneration needed for step {step_number}: prerequisite step {prereq_step} data changed")
                return True
    
    return False

def update_data_timestamp(step_number):
    """Update timestamp when step data is modified"""
    try:
        if 'patient_data' not in session:
            initialize_session()
        
        if 'data_timestamps' not in session['patient_data']:
            session['patient_data']['data_timestamps'] = {}
        
        # Ensure step_number is always stored as string for JSON serialization
        session['patient_data']['data_timestamps'][str(step_number)] = datetime.now().isoformat()
        print(f"Updated data timestamp for step {step_number}")
    except Exception as e:
        print(f"Error updating data timestamp for step {step_number}: {str(e)}")

def update_llm_timestamp(step_number):
    """Update timestamp when LLM response is generated"""
    try:
        if 'patient_data' not in session:
            initialize_session()
        
        if 'llm_timestamps' not in session['patient_data']:
            session['patient_data']['llm_timestamps'] = {}
        
        # Ensure step_number is always stored as string for JSON serialization
        session['patient_data']['llm_timestamps'][str(step_number)] = datetime.now().isoformat()
        print(f"Updated LLM timestamp for step {step_number}")
    except Exception as e:
        print(f"Error updating LLM timestamp for step {step_number}: {str(e)}")

def call_gpt4(prompt, context_data=None):
    """Call GPT-4 API with medical expertise"""
    try:
        system_prompt = """You are an expert medical AI assistant with comprehensive knowledge of:
        - Clinical medicine and diagnostics
        - Patient assessment and medical history taking
        - ICD-10 coding and medical terminology
        - Vital signs interpretation and medical parameters
        - Medical imaging and diagnostic procedures
        - Pharmacology and drug interactions
        - Medical guidelines and best practices

        Always provide medically accurate, evidence-based responses. Consider patient safety first.
        Format your responses clearly and professionally."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        
        if context_data:
            context_text = f"Patient Context: {json.dumps(context_data, indent=2)}"
            messages.append({"role": "user", "content": context_text})
        
        # Set the API key if not already set
        # Get API key
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            print("WARNING: OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
            raise Exception("OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
        
        print(f"DEBUG: Using API key: {api_key[:15]}...{api_key[-4:]}")
        print(f"Making API call to GPT-4 with {len(messages)} messages")
        
        # Create a fresh OpenAI client to ensure we're using the correct API key
        from openai import OpenAI
        fresh_client = OpenAI(api_key=api_key)
        
        # Use the new OpenAI API format (v1.0.0+)
        response = fresh_client.chat.completions.create(
            model="gpt-4.1-nano",
            messages=messages,
            max_tokens=2000,
            temperature=0.3
        )
        
        result = response.choices[0].message.content
        print(f"GPT-4 response received successfully: {len(result)} characters")
        return result
        
    except Exception as e:
        print(f"Error calling GPT-4: {str(e)}")
        raise e

def get_mock_diagnosis():
    """Return a mock diagnosis for testing when API is not available"""
    return '''
    {
        "primary_diagnosis": {
            "icd_code": "Z00.00",
            "condition_name": "Encounter for general adult medical examination without abnormal findings",
            "common_name": "General health checkup",
            "confidence": "85%",
            "clinical_reasoning": "Based on the patient data provided, this appears to be a routine medical assessment without significant abnormal findings requiring immediate medical intervention.",
            "supporting_findings": ["Normal vital signs within acceptable ranges", "No acute symptoms reported", "Routine medical evaluation"]
        },
        "differential_diagnoses": [
            {
                "icd_code": "Z71.3",
                "condition_name": "Dietary counseling and surveillance",
                "common_name": "Nutritional guidance needed",
                "confidence": "60%",
                "clinical_reasoning": "Patient may benefit from dietary assessment and nutritional counseling.",
                "supporting_findings": ["BMI assessment completed", "General health maintenance"]
            }
        ],
        "recommendations": {
            "immediate_actions": ["Continue current medications as prescribed", "Monitor vital signs regularly"],
            "follow_up": ["Schedule routine follow-up in 6-12 months", "Discuss any new symptoms with healthcare provider"],
            "lifestyle": ["Maintain healthy diet", "Regular exercise as tolerated", "Adequate sleep and stress management"],
            "medications": ["Review current medications with healthcare provider"],
            "tests_needed": ["Consider routine blood work if not done recently", "Age-appropriate screening tests"]
        },
        "risk_assessment": {
            "urgency": "low",
            "prognosis": "Good with proper healthcare maintenance",
            "complications": ["Monitor for any changes in symptoms", "Regular health monitoring recommended"]
        }
    }
    '''

def get_mock_questions():
    """Return mock follow-up questions for testing"""
    return '''
    {
        "questions": [
            {
                "id": "q1",
                "question": "How long have you been taking your current medications?",
                "category": "medications",
                "priority": "medium",
                "reasoning": "Understanding medication duration helps with assessment"
            },
            {
                "id": "q2",
                "question": "Have you experienced any changes in your energy levels recently?",
                "category": "symptoms",
                "priority": "medium",
                "reasoning": "Energy changes can indicate various health conditions"
            },
            {
                "id": "q3",
                "question": "Do you have any allergies to medications or foods?",
                "category": "allergies",
                "priority": "high",
                "reasoning": "Allergy information is critical for safe medical care"
            }
        ],
        "critical_flags": []
    }
    '''

def get_mock_analysis():
    """Return mock complaint analysis for testing"""
    return '''
    {
        "analysis_questions": [
            {
                "id": "analysis_q1",
                "question": "On a scale of 1-10, how would you rate the severity of your symptoms?",
                "category": "severity",
                "priority": "high",
                "reasoning": "Symptom severity assessment is crucial for proper evaluation"
            },
            {
                "id": "analysis_q2", 
                "question": "Have these symptoms affected your daily activities?",
                "category": "functional_impact",
                "priority": "medium",
                "reasoning": "Understanding functional impact helps assess significance"
            }
        ],
        "red_flags": [],
        "recommendations": {
            "immediate": "Continue monitoring symptoms",
            "follow_up": "Discuss with healthcare provider if symptoms persist"
        }
    }
    '''

def calculate_bmi(height, weight, height_unit='cm', weight_unit='kg'):
    """Calculate BMI from height and weight"""
    try:
        height_val = float(height)
        weight_val = float(weight)
        
        # Convert to metric if needed
        if height_unit == 'inches':
            height_val = height_val * 2.54
        if weight_unit == 'lbs':
            weight_val = weight_val * 0.453592
            
        # Calculate BMI
        height_m = height_val / 100
        bmi = weight_val / (height_m ** 2)
        return round(bmi, 1)
    except:
        return None

def generate_fallback_analysis(patient_data):
    """Generate fallback analysis when GPT-4 fails"""
    complaint_text = ""
    if patient_data.get('complaints'):
        complaint_text = patient_data['complaints'].get('raw_text', '')
    
    # Extract basic labels from complaint text
    basic_labels = []
    common_symptoms = ['pain', 'fever', 'headache', 'nausea', 'vomiting', 'fatigue', 'dizziness', 'cough', 'chest pain', 'abdominal pain']
    
    for symptom in common_symptoms:
        if symptom.lower() in complaint_text.lower():
            basic_labels.append({
                "label": symptom.capitalize(),
                "primary": symptom in ['pain', 'fever', 'headache'],
                "extracted_from": "Patient complaint text",
                "clinical_significance": f"{symptom.capitalize()} requires clinical evaluation"
            })
    
    if not basic_labels:
        basic_labels.append({
            "label": "General symptoms",
            "primary": True,
            "extracted_from": "Patient complaint text",
            "clinical_significance": "Patient-reported symptoms require medical assessment"
        })
    
    # Generate questions with proper radio button options
    questions = []
    for i, label in enumerate(basic_labels[:8]):  # Limit to 8 questions
        if 'pain' in label['label'].lower():
            questions.append({
                "question": f"How would you describe the intensity of your {label['label'].lower()}?",
                "purpose": "Assess pain severity for clinical evaluation",
                "category": "symptom_analysis",
                "options": [
                    {"value": "mild", "text": "Mild (1-3 out of 10)", "clinical_significance": "Low intensity pain"},
                    {"value": "moderate", "text": "Moderate (4-6 out of 10)", "clinical_significance": "Moderate pain affecting daily activities"},
                    {"value": "severe", "text": "Severe (7-8 out of 10)", "clinical_significance": "High intensity pain requiring attention"},
                    {"value": "extreme", "text": "Extreme (9-10 out of 10)", "clinical_significance": "Severe pain requiring immediate care"}
                ]
            })
        elif 'fever' in label['label'].lower():
            questions.append({
                "question": "How long have you had fever symptoms?",
                "purpose": "Determine fever duration for diagnosis",
                "category": "symptom_analysis",
                "options": [
                    {"value": "hours", "text": "A few hours", "clinical_significance": "Acute onset fever"},
                    {"value": "1-2days", "text": "1-2 days", "clinical_significance": "Recent onset fever"},
                    {"value": "3-7days", "text": "3-7 days", "clinical_significance": "Ongoing fever requiring evaluation"},
                    {"value": "week_plus", "text": "More than a week", "clinical_significance": "Prolonged fever needs investigation"}
                ]
            })
        else:
            questions.append({
                "question": f"How often do you experience {label['label'].lower()}?",
                "purpose": "Assess symptom frequency",
                "category": "symptom_analysis",
                "options": [
                    {"value": "constant", "text": "Constantly", "clinical_significance": "Persistent symptom"},
                    {"value": "frequent", "text": "Several times a day", "clinical_significance": "Frequent occurrence"},
                    {"value": "occasional", "text": "Occasionally", "clinical_significance": "Intermittent symptom"},
                    {"value": "rare", "text": "Rarely", "clinical_significance": "Infrequent occurrence"}
                ]
            })
    
    return {
        "complaint_labels": basic_labels,
        "features_for_labels": [
            {
                "label": label["label"],
                "features": [
                    {
                        "feature": "Presence",
                        "value": "Present",
                        "clinical_relevance": "Patient reports this symptom"
                    },
                    {
                        "feature": "Severity",
                        "value": "To be determined",
                        "clinical_relevance": "Severity assessment needed"
                    }
                ]
            } for label in basic_labels
        ],
        "feature_label_matrix": [
            {
                "feature": "Patient-reported symptoms",
                "associated_labels": [label["label"] for label in basic_labels],
                "strength": "moderate",
                "diagnostic_value": "Self-reported symptoms provide initial assessment direction"
            }
        ],
        "correlated_labels": [
            {
                "primary_label": basic_labels[0]["label"] if basic_labels else "General symptoms",
                "correlated_label": basic_labels[1]["label"] if len(basic_labels) > 1 else "Associated symptoms",
                "correlation_type": "commonly_associated",
                "clinical_significance": "Symptoms often present together in various conditions",
                "example": "Multiple symptoms may indicate systemic condition requiring evaluation"
            }
        ],
        "correlated_questions": questions,
        "medical_imaging_recommendations": [
            {
                "imaging_type": "Blood test",
                "reason": "Basic laboratory workup for symptom evaluation",
                "urgency": "routine",
                "uploadable": True,
                "target_labels": [label["label"] for label in basic_labels]
            },
            {
                "imaging_type": "X-ray",
                "reason": "Imaging if physical symptoms suggest structural issues",
                "urgency": "routine",
                "uploadable": True,
                "target_labels": [label["label"] for label in basic_labels if 'pain' in label["label"].lower()]
            }
        ]
    }

def generate_fallback_icd_diagnosis(patient_data):
    """Generate fallback ICD diagnosis when GPT-4 fails"""
    
    # Get basic patient info for diagnosis context
    age = patient_data.get('registration', {}).get('age', 'Unknown')
    gender = patient_data.get('registration', {}).get('gender', 'Unknown')
    vitals = patient_data.get('vitals', {})
    complaints = patient_data.get('complaints', {})
    
    # Basic ICD codes based on common presentations
    fallback_diagnoses = [
        {
            "rank": 1,
            "icd_code": "Z00.00",
            "disease_name": "Encounter for general adult medical examination without abnormal findings",
            "common_name": "General health checkup",
            "confidence_percentage": 70,
            "evidence_score": "MEDIUM",
            "supporting_data": ["Patient presenting for medical assessment"],
            "icd_category": "General Medical",
            "clinical_reasoning": "Default diagnosis for general medical evaluation without specific abnormal findings"
        },
        {
            "rank": 2,
            "icd_code": "R50.9",
            "disease_name": "Fever, unspecified",
            "common_name": "Fever of unknown origin",
            "confidence_percentage": 50,
            "evidence_score": "LOW",
            "supporting_data": ["General symptom assessment"],
            "icd_category": "Symptoms and Signs",
            "clinical_reasoning": "Common presenting symptom requiring evaluation"
        },
        {
            "rank": 3,
            "icd_code": "R06.02",
            "disease_name": "Shortness of breath",
            "common_name": "Difficulty breathing",
            "confidence_percentage": 45,
            "evidence_score": "LOW",
            "supporting_data": ["Respiratory symptom evaluation"],
            "icd_category": "Respiratory",
            "clinical_reasoning": "Common respiratory complaint"
        }
    ]
    
    # Adjust based on actual patient data if available
    if complaints.get('raw_text'):
        complaint_text = complaints['raw_text'].lower()
        if 'pain' in complaint_text:
            fallback_diagnoses.insert(1, {
                "rank": 2,
                "icd_code": "R52",
                "disease_name": "Pain, unspecified",
                "common_name": "General pain",
                "confidence_percentage": 60,
                "evidence_score": "MEDIUM",
                "supporting_data": ["Patient reports pain symptoms"],
                "icd_category": "Symptoms and Signs",
                "clinical_reasoning": "Patient-reported pain requiring evaluation"
            })
    
    return {
        "icd_diagnoses": fallback_diagnoses[:10],  # Max 10 diagnoses
        "primary_icd": {
            "icd_code": fallback_diagnoses[0]["icd_code"],
            "disease_name": fallback_diagnoses[0]["disease_name"],
            "confidence": f"{fallback_diagnoses[0]['confidence_percentage']}%",
            "rationale": "Most appropriate diagnosis based on available information"
        },
        "system_analysis": {
            "total_data_points": "Limited data available for analysis",
            "key_indicators": ["Basic patient presentation", "General medical assessment"],
            "excluded_codes": ["Specific disease codes pending additional evaluation"],
            "diagnostic_certainty": "Low - requires additional clinical assessment"
        },
        "icd_coding_notes": {
            "coding_methodology": "Conservative approach using general diagnostic codes",
            "differential_approach": "Broad differential pending additional information",
            "limitations": "Limited patient data available for specific diagnosis"
        }
    }

# Routes
@app.route('/')
def home():
    initialize_session()
    return render_template('index.html')

# Session management routes
@app.route('/get_session_info')
def get_session_info():
    initialize_session()
    patient_data = session.get('patient_data', {})
    return jsonify({
        'success': True,
        'step_completed': patient_data.get('step_completed', 0),
        'session_id': patient_data.get('session_id', '')
    })

@app.route('/clear_session', methods=['POST'])
def clear_session():
    session.clear()
    return jsonify({'success': True, 'message': 'Session cleared successfully'})

def invalidate_downstream_steps(from_step):
    """Clear data from downstream steps when earlier step is modified"""
    try:
        patient_data = session.get('patient_data', {})
        
        if from_step <= 1:
            # Clear all downstream data
            patient_data['vitals'] = {}
            patient_data['follow_up_questions'] = {}
            patient_data['complaints'] = {}
            patient_data['complaint_analysis'] = {}
            patient_data['diagnosis'] = {}
        elif from_step <= 2:
            # Clear from step 3 onwards
            patient_data['follow_up_questions'] = {}
            patient_data['complaints'] = {}
            patient_data['complaint_analysis'] = {}
            patient_data['diagnosis'] = {}
        elif from_step <= 3:
            # Clear from step 4 onwards
            patient_data['complaints'] = {}
            patient_data['complaint_analysis'] = {}
            patient_data['diagnosis'] = {}
        elif from_step <= 4:
            # Clear from step 5 onwards
            patient_data['complaint_analysis'] = {}
            patient_data['diagnosis'] = {}
        elif from_step <= 5:
            # Clear diagnosis only
            patient_data['diagnosis'] = {}
        
        # Reset step completed to current step
        patient_data['step_completed'] = from_step
        session.modified = True
        print(f"Invalidated downstream steps from step {from_step}")
    except Exception as e:
        print(f"Error invalidating downstream steps from step {from_step}: {str(e)}")

# Step 1: Patient Registration
@app.route('/step1')
def step1():
    initialize_session()
    return render_template('step1.html')

@app.route('/save_registration', methods=['POST'])
def save_registration():
    try:
        print("Starting save_registration")
        initialize_session()
        
        # Check if this is a modification of existing data
        existing_registration = session['patient_data'].get('registration', {})
        is_modification = bool(existing_registration)
        
        registration_data = {
            'age': request.form.get('age'),
            'gender': request.form.get('gender'),
            'location': request.form.get('location'),
            'ethnicity': request.form.get('ethnicity'),
            'diabetic': request.form.get('diabetic'),
            'hypertension': request.form.get('hypertension'),
            'vaccine_history': request.form.get('vaccine_history'),
            'blood_group': request.form.get('blood_group'),
            'family_history_diabetes': request.form.get('family_history_diabetes'),
            'family_history_hypertension': request.form.get('family_history_hypertension'),
            'family_history_other': request.form.get('family_history_other'),
            'travel_history': request.form.get('travel_history'),
            'pregnant': request.form.get('pregnant'),
            'children': request.form.get('children'),
            'occupation': request.form.get('occupation'),
            'emr_id': request.form.get('emr_id'),
            'current_medications': request.form.get('current_medications'),
            'completed_at': datetime.now().isoformat()
        }
        
        print(f"Registration data collected: {len(registration_data)} fields")
        
        session['patient_data']['registration'] = registration_data
        session['patient_data']['step_completed'] = 1
        
        # Update data timestamp for this step
        update_data_timestamp(1)
        
        # If this is a modification, invalidate downstream steps
        if is_modification:
            invalidate_downstream_steps(1)
        
        session.modified = True
        
        print("Registration saved successfully")
        return jsonify({'success': True, 'message': 'Registration completed successfully'})
        
    except Exception as e:
        print(f"Error in save_registration: {str(e)}")
        return jsonify({'success': False, 'error': f'Failed to save registration: {str(e)}'})

# Step 2: Vital Signs
@app.route('/step2')
def step2():
    if not validate_session_step(1):
        return redirect('/')
    return render_template('step2.html')

@app.route('/save_vitals', methods=['POST'])
def save_vitals():
    try:
        if not validate_session_step(1):
            return jsonify({'success': False, 'error': 'Please complete registration first'})
        
        # Check if this is a modification of existing data
        existing_vitals = session['patient_data'].get('vitals', {})
        is_modification = bool(existing_vitals)
        
        vitals_data = {
            'pulse_rate': request.form.get('pulse_rate'),
            'systolic_bp': request.form.get('systolic_bp'),
            'diastolic_bp': request.form.get('diastolic_bp'),
            'oxygen_saturation': request.form.get('oxygen_saturation'),
            'blood_sugar': request.form.get('blood_sugar'),
            'heart_rate': request.form.get('heart_rate'),
            'temperature': request.form.get('temperature'),
            'temperature_unit': request.form.get('temperature_unit', 'celsius'),
            'weight': request.form.get('weight'),
            'weight_unit': request.form.get('weight_unit', 'kg'),
            'height': request.form.get('height'),
            'height_unit': request.form.get('height_unit', 'cm'),
            'muscle_mass': request.form.get('muscle_mass'),
            'fat_mass': request.form.get('fat_mass'),
            'ecg_available': request.form.get('ecg_available'),
            'tongue_photo': request.form.get('tongue_photo'),
            'throat_photo': request.form.get('throat_photo'),
            'eye_photo': request.form.get('eye_photo'),
            'completed_at': datetime.now().isoformat()
        }
        
        # Calculate BMI
        if vitals_data['height'] and vitals_data['weight']:
            bmi = calculate_bmi(
                vitals_data['height'], 
                vitals_data['weight'],
                vitals_data['height_unit'],
                vitals_data['weight_unit']
            )
            vitals_data['bmi'] = bmi
        
        session['patient_data']['vitals'] = vitals_data
        session['patient_data']['step_completed'] = 2
        
        # Update data timestamp for this step
        update_data_timestamp(2)
        
        # If this is a modification, invalidate downstream steps
        if is_modification:
            invalidate_downstream_steps(2)
        
        session.modified = True
        
        return jsonify({'success': True, 'bmi': vitals_data.get('bmi'), 'message': 'Vitals saved successfully'})
        
    except Exception as e:
        print(f"Error in save_vitals: {str(e)}")
        return jsonify({'success': False, 'error': f'Failed to save vitals: {str(e)}'})

# Step 3: LLM Follow-up Questions
@app.route('/step3')
def step3():
    if not validate_session_step(2):
        return redirect('/')
    return render_template('step3.html')

@app.route('/generate_followup_questions', methods=['POST'])
def generate_followup_questions():
    if not validate_session_step(2):
        return jsonify({'success': False, 'error': 'Please complete previous steps'})
    
    # Check if we need to regenerate LLM response
    if not needs_llm_regeneration(3):
        # Return existing questions if no regeneration needed
        existing_questions = session['patient_data'].get('follow_up_questions', {}).get('questions')
        if existing_questions:
            print("Using existing follow-up questions (no regeneration needed)")
            return jsonify({'success': True, 'questions': existing_questions})
    
    print("Generating new follow-up questions (regeneration needed)")
    patient_data = session['patient_data']
    
    prompt = f"""
    You are a medical expert analyzing patient data. Based on the patient's registration and vital signs, generate appropriate follow-up questions.

    PATIENT DATA FOR ANALYSIS:
    Registration Data: {json.dumps(patient_data.get('registration', {}), indent=2)}
    Vital Signs Data: {json.dumps(patient_data.get('vitals', {}), indent=2)}

    VITAL SIGNS NORMAL RANGES FOR ANALYSIS:
    1. BLOOD PRESSURE: Normal 90-120/60-80 mmHg
    2. HEART RATE/PULSE: Normal 60-100 bpm  
    3. TEMPERATURE: Normal 97.0-99.5°F (36.1-37.5°C)
    4. OXYGEN SATURATION: Normal >95%
    5. BLOOD SUGAR: Normal fasting 70-100 mg/dL, random <140 mg/dL
    6. BMI: Normal 18.5-24.9

    QUESTION GENERATION STRATEGY:
    
    IF VITAL SIGNS ARE NORMAL:
    - Generate 6-8 general medical history questions
    - Focus on symptoms, medical history, lifestyle, and general health
    - Ask about family history, medications, allergies
    - Include preventive care questions
    - Do NOT mention specific vital sign values
    
    IF ANY VITAL SIGNS ARE ABNORMAL:
    - FIRST: Generate 3-4 questions specifically targeting each abnormal vital sign
    - Include exact abnormal values and normal ranges in those questions
    - Ask about duration, onset, associated symptoms for abnormal findings
    - THEN: Add 4-6 general medical questions
    - Prioritize abnormal findings as "critical" or "high" priority

    MANDATORY REQUIREMENTS:
    - Generate 8-12 questions total
    - If vitals are normal, focus on general health assessment
    - If vitals are abnormal, flag them specifically with exact values
    - Consider patient's age, gender, and medical history
    - Mark abnormal vital questions as high priority

    RESPONSE FORMAT (JSON):
    {{
        "questions": [
            {{
                "id": "q1",
                "question": "Question text here",
                "category": "vitals_abnormal|general_health|medical_history|symptoms|medications|lifestyle",
                "priority": "critical|high|medium|low",
                "reasoning": "Why this question is important for this patient",
                "abnormal_finding": "only if this targets an abnormal vital sign - describe the finding",
                "normal_range": "only if abnormal - what the normal range should be"
            }}
        ],
        "vital_status": {{
            "all_normal": true/false,
            "abnormal_findings": ["List specific abnormal vital signs with values"],
        }},
        "critical_flags": ["List any immediately concerning findings requiring urgent attention"]
    }}

    CRITICAL: Analyze the actual vital sign values. If all are normal, ask general health questions. If any are abnormal, specifically flag them with exact values and ask targeted questions about those abnormalities.
    """
    
    try:
        print(f"Starting LLM API call for follow-up questions generation")
        response = call_gpt4(prompt, patient_data)
        print(f"LLM response received: {len(response) if response else 0} characters")
        
        if not response or response.strip() == "":
            raise Exception("Empty response from GPT-4")
        
        # Parse JSON response
        if response.startswith('```json'):
            response = response[7:-3]
        elif response.startswith('```'):
            response = response[3:-3]
        
        # Clean up the response
        response = response.strip()
        
        print(f"Parsing JSON response: {response[:200]}...")
        
        # Extract JSON from response (handle cases where LLM adds explanatory text)
        json_start = response.find('{')
        json_end = response.rfind('}') + 1
        
        if json_start == -1 or json_end == 0:
            raise Exception("No JSON object found in LLM response")
        
        json_content = response[json_start:json_end]
        questions_data = json.loads(json_content)
        
        # Validate the response structure
        if not questions_data.get('questions'):
            raise Exception("No questions found in LLM response")
        
        session['patient_data']['follow_up_questions']['generated_questions'] = questions_data
        session['patient_data']['follow_up_questions']['generated_at'] = datetime.now().isoformat()
        
        # Update LLM timestamp for this step
        update_llm_timestamp(3)
        
        session.modified = True
        
        print(f"Successfully generated {len(questions_data.get('questions', []))} follow-up questions")
        return jsonify({
            'success': True, 
            'questions': questions_data.get('questions', []), 
            'critical_flags': questions_data.get('critical_flags', []),
            'vital_analysis': questions_data.get('vital_analysis', {}),
            'source': 'llm_generated'
        })
        
    except json.JSONDecodeError as e:
        print(f"JSON parsing error in follow-up questions: {str(e)}")
        print(f"Raw response that failed to parse: {response if 'response' in locals() else 'No response'}")
        return jsonify({
            'success': False,
            'error': f'Failed to parse LLM response: {str(e)}',
            'raw_response': response if 'response' in locals() else None
        })
        
    except Exception as e:
        print(f"Critical error in follow-up questions generation: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Failed to generate follow-up questions: {str(e)}',
            'message': 'Please check your internet connection and try again.'
        })

@app.route('/save_followup_answers', methods=['POST'])
def save_followup_answers():
    if not validate_session_step(2):
        return jsonify({'success': False, 'error': 'Please complete previous steps'})
    
    # Check if this is a modification of existing data
    existing_answers = session['patient_data'].get('follow_up_questions', {}).get('answers', {})
    is_modification = bool(existing_answers)
    
    answers = request.json.get('answers', {})
    
    session['patient_data']['follow_up_questions']['answers'] = answers
    session['patient_data']['follow_up_questions']['completed_at'] = datetime.now().isoformat()
    session['patient_data']['step_completed'] = 3
    
    # Update data timestamp for this step
    update_data_timestamp(3)
    
    # If this is a modification, invalidate downstream steps
    if is_modification:
        invalidate_downstream_steps(3)
    
    session.modified = True
    
    return jsonify({'success': True, 'message': 'Follow-up answers saved successfully'})

# Step 4: Open-ended Complaints
@app.route('/step4')
def step4():
    if not validate_session_step(3):
        return redirect('/')
    return render_template('step4.html')

@app.route('/save_complaints', methods=['POST'])
def save_complaints():
    if not validate_session_step(3):
        return jsonify({'success': False, 'error': 'Please complete previous steps'})
    
    # Check if this is a modification of existing data
    existing_complaints = session['patient_data'].get('complaints', {})
    is_modification = bool(existing_complaints)
    
    complaint_text = request.form.get('complaint_text', '')
    
    # Use LLM to extract and structure complaint information
    prompt = f"""
    Analyze the following patient complaint and extract structured medical information:

    PATIENT COMPLAINT: "{complaint_text}"

    PATIENT CONTEXT:
    {json.dumps(session['patient_data'], indent=2)}

    Extract and structure the following (JSON format):
    {{
        "chief_complaint": "Primary complaint in medical terms",
        "symptoms": [
            {{
                "symptom": "symptom name",
                "onset": "when it started",
                "duration": "how long",
                "severity": "scale 1-10 or mild/moderate/severe",
                "quality": "description of symptom",
                "location": "anatomical location if applicable",
                "radiation": "does it spread elsewhere",
                "timing": "constant/intermittent/specific times",
                "exacerbating_factors": "what makes it worse",
                "relieving_factors": "what makes it better",
                "associated_symptoms": ["other related symptoms"]
            }}
        ],
        "medical_labels": ["standardized medical terms for symptoms"],
        "urgency_level": "low|medium|high|critical",
        "red_flags": ["any concerning symptoms requiring immediate attention"]
    }}

    Be thorough in extracting all medical details from the narrative.
    """
    
    try:
        response = call_gpt4(prompt, session['patient_data'])
        
        if response.startswith('```json'):
            response = response[7:-3]
        
        structured_complaints = json.loads(response)
        
        session['patient_data']['complaints'] = {
            'raw_text': complaint_text,
            'structured_data': structured_complaints,
            'completed_at': datetime.now().isoformat()
        }
        session['patient_data']['step_completed'] = 4
        
        # Update data and LLM timestamps for this step
        update_data_timestamp(4)
        update_llm_timestamp(4)
        
        # If this is a modification, invalidate downstream steps
        if is_modification:
            invalidate_downstream_steps(4)
        
        session.modified = True
        
        return jsonify({'success': True, 'structured_data': structured_complaints})
        
    except Exception as e:
        # Save raw complaint even if structuring fails
        session['patient_data']['complaints'] = {
            'raw_text': complaint_text,
            'structured_data': None,
            'error': str(e),
            'completed_at': datetime.now().isoformat()
        }
        session['patient_data']['step_completed'] = 4
        
        # Update data timestamp even on error
        update_data_timestamp(4)
        
        # If this is a modification, invalidate downstream steps
        if is_modification:
            invalidate_downstream_steps(4)
        
        session.modified = True
        
        return jsonify({'success': True, 'message': 'Complaint saved successfully'})

# Step 5: Enhanced LLM Complaint Analysis
@app.route('/step5')
def step5():
    if not validate_session_step(4):
        return redirect('/')
    return render_template('step5.html')

@app.route('/analyze_complaints', methods=['POST'])
def analyze_complaints():
    if not validate_session_step(4):
        return jsonify({'success': False, 'error': 'Please complete previous steps'})
    
    # Check if complaints exist - if not, return error
    if not session['patient_data'].get('complaints'):
        return jsonify({'success': False, 'error': 'Please enter your complaints in Step 4 first'})
    
    print("Generating enhanced complaint analysis...")
    patient_data = session['patient_data']
    
    # Extract complaint text from Step 4
    complaint_text = ""
    if patient_data.get('complaints'):
        complaint_text = patient_data['complaints'].get('raw_text', '')
    
    # Extract vital signs data for analysis
    vitals_data = patient_data.get('vitals', {})
    registration_data = patient_data.get('registration', {})
    
    # Check for out of range vitals
    vital_concerns = []
    if vitals_data.get('temperature'):
        temp = float(vitals_data['temperature'])
        if temp > 100.4:
            vital_concerns.append(f"Elevated temperature: {temp}°F")
        elif temp < 96.0:
            vital_concerns.append(f"Low temperature: {temp}°F")
    
    if vitals_data.get('blood_pressure_systolic') and vitals_data.get('blood_pressure_diastolic'):
        systolic = int(vitals_data['blood_pressure_systolic'])
        diastolic = int(vitals_data['blood_pressure_diastolic'])
        if systolic > 140 or diastolic > 90:
            vital_concerns.append(f"High blood pressure: {systolic}/{diastolic}")
        elif systolic < 90 or diastolic < 60:
            vital_concerns.append(f"Low blood pressure: {systolic}/{diastolic}")
    
    if vitals_data.get('heart_rate'):
        hr = int(vitals_data['heart_rate'])
        if hr > 100:
            vital_concerns.append(f"Elevated heart rate: {hr} bpm")
        elif hr < 60:
            vital_concerns.append(f"Low heart rate: {hr} bpm")
    
    prompt = f"""
    Perform comprehensive medical symptom analysis with the following requirements:

    PATIENT COMPLAINT: "{complaint_text}"

    PATIENT CONTEXT:
    Registration: {json.dumps(registration_data, indent=2)}
    Vitals: {json.dumps(vitals_data, indent=2)}
    Vital Concerns: {vital_concerns}

    ANALYSIS REQUIREMENTS:
    1. COMPLAINT LABEL EXTRACTION: Extract precise medical labels/terms from symptoms
    2. CORRELATED QUESTIONS: Generate 8-12 targeted questions (90% focused on symptom analysis, 10% on vital signs/registration correlations)
    3. FEATURES FOR LABELS: Clinical features and characteristics for each label
    4. FEATURE-LABEL MATRIX: Relationships between clinical features and complaint labels
    5. CORRELATED LABELS: Symptom correlations and associations
    6. MEDICAL IMAGING RECOMMENDATIONS: Suggest relevant past tests/imaging

    CORRELATED QUESTIONS FOCUS:
    - 90% should focus on onset, frequency, intensity, quality, triggers, relieving factors of current symptoms
    - 10% should address any vital sign abnormalities or critical registration correlations
    - Each question should have 4-5 specific radio button options
    - Focus on diagnostic differentiation

    RESPONSE FORMAT (JSON):
    {{
        "complaint_labels": [
            {{
                "label": "Medical complaint/symptom name",
                "primary": true/false,
                "extracted_from": "Source text where identified",
                "clinical_significance": "Medical significance"
            }}
        ],
        "features_for_labels": [
            {{
                "label": "complaint label",
                "features": [
                    {{
                        "feature": "Clinical feature name",
                        "value": "Present/Absent/Severity",
                        "clinical_relevance": "Why this matters diagnostically"
                    }}
                ]
            }}
        ],
        "feature_label_matrix": [
            {{
                "feature": "Clinical feature",
                "associated_labels": ["label1", "label2"],
                "strength": "strong|moderate|weak",
                "diagnostic_value": "How this helps diagnosis"
            }}
        ],
        "correlated_labels": [
            {{
                "primary_label": "Main symptom",
                "correlated_label": "Related symptom",
                "correlation_type": "commonly_associated|causal|temporal",
                "clinical_significance": "What this suggests",
                "example": "Clinical example"
            }}
        ],
        "correlated_questions": [
            {{
                "question": "Specific diagnostic question about onset/frequency/intensity",
                "purpose": "What information this gathers",
                "category": "symptom_analysis|vital_correlation|registration_correlation",
                "options": [
                    {{
                        "value": "option_key",
                        "text": "Option text",
                        "clinical_significance": "What this answer indicates"
                    }}
                ]
            }}
        ],
        "medical_imaging_recommendations": [
            {{
                "imaging_type": "X-ray|CT|MRI|Ultrasound|Blood test|ECG",
                "reason": "Why this test would be helpful",
                "urgency": "immediate|routine|follow_up",
                "uploadable": true,
                "target_labels": ["which symptoms this addresses"]
            }}
        ]
    }}

    Generate precise, medically accurate analysis with detailed correlated questions.
    """
    
    try:
        print(f"Making GPT-4 API call for enhanced complaint analysis...")
        response = call_gpt4(prompt, patient_data)
        print(f"GPT-4 response received: {len(response) if response else 0} characters")
        
        if not response or response.strip() == "":
            raise Exception("Empty response from GPT-4")
        
        # Clean the response
        if response.startswith('```json'):
            response = response[7:-3]
        elif response.startswith('```'):
            response = response[3:-3]
        
        response = response.strip()
        
        analysis_data = json.loads(response)
        
        session['patient_data']['complaint_analysis'] = {
            'analysis': analysis_data,
            'completed_at': datetime.now().isoformat()
        }
        session['patient_data']['step_completed'] = 5
        
        session.modified = True
        
        return jsonify({'success': True, 'analysis': analysis_data})
        
    except json.JSONDecodeError as e:
        print(f"JSON decode error: {str(e)}")
        print(f"Raw response: {response}")
        # Return fallback analysis
        fallback_analysis = generate_fallback_analysis(patient_data)
        session['patient_data']['complaint_analysis'] = {
            'analysis': fallback_analysis,
            'completed_at': datetime.now().isoformat(),
            'fallback': True
        }
        session['patient_data']['step_completed'] = 5
        session.modified = True
        return jsonify({'success': True, 'analysis': fallback_analysis, 'fallback': True})
        
    except Exception as e:
        print(f"Error in complaint analysis: {str(e)}")
        # Return fallback analysis
        fallback_analysis = generate_fallback_analysis(patient_data)
        session['patient_data']['complaint_analysis'] = {
            'analysis': fallback_analysis,
            'completed_at': datetime.now().isoformat(),
            'fallback': True
        }
        session['patient_data']['step_completed'] = 5
        session.modified = True
        return jsonify({'success': True, 'analysis': fallback_analysis, 'fallback': True})

@app.route('/save_question_responses', methods=['POST'])
def save_question_responses():
    try:
        print(f"DEBUG: save_question_responses called")
        print(f"DEBUG: session has patient_data: {'patient_data' in session}")
        if 'patient_data' in session:
            print(f"DEBUG: current step_completed: {session['patient_data'].get('step_completed', 'None')}")
        
        if not validate_session_step(4):  # Changed from 5 to 4 - need complaints to be saved
            return jsonify({'success': False, 'error': 'Please complete previous steps'})
        
        responses = request.json.get('responses', {})
        print(f"DEBUG: received {len(responses)} responses")
        
        session['patient_data']['question_responses'] = {
            'responses': responses,
            'completed_at': datetime.now().isoformat()
        }
        session['patient_data']['step_completed'] = 6  # Update step completion
        
        session.modified = True
        print(f"DEBUG: successfully saved responses, step_completed now: 6")
        
        return jsonify({'success': True, 'message': 'Question responses saved successfully'})
    except Exception as e:
        print(f"ERROR in save_question_responses: {str(e)}")
        return jsonify({'success': False, 'error': f'Server error: {str(e)}'})

@app.route('/step6')
def step6():
    if not validate_session_step(6):
        return redirect('/')
    return render_template('step6.html')

@app.route('/generate_icd_diagnosis', methods=['POST'])
def generate_icd_diagnosis():
    if not validate_session_step(6):
        return jsonify({'success': False, 'error': 'Please complete previous steps'})
    
    print("Generating comprehensive ICD diagnosis...")
    patient_data = session['patient_data']
    
    # Extract all available data
    registration_data = patient_data.get('registration', {})
    vitals_data = patient_data.get('vitals', {})
    follow_up_answers = patient_data.get('follow_up_questions', {}).get('answers', {})
    complaints_data = patient_data.get('complaints', {})
    complaint_analysis = patient_data.get('complaint_analysis', {}).get('analysis', {})
    question_responses = patient_data.get('question_responses', {}).get('responses', {})
    medical_images = patient_data.get('medical_images', [])
    
    # Create comprehensive medical profile
    prompt = f"""
    COMPREHENSIVE MEDICAL DIAGNOSIS ANALYSIS

    You are a highly experienced diagnostic physician with extensive knowledge of medical textbooks, clinical patterns, symptom correlations, and ICD-10 coding. Analyze ALL the provided patient data as a complete medical picture of ONE PATIENT and provide the most accurate ICD-10 diagnostic codes.

    COMPLETE PATIENT PROFILE:
    
    PATIENT DEMOGRAPHICS & REGISTRATION:
    {json.dumps(registration_data, indent=2)}
    
    VITAL SIGNS:
    {json.dumps(vitals_data, indent=2)}
    
    FOLLOW-UP QUESTIONNAIRE RESPONSES:
    {json.dumps(follow_up_answers, indent=2)}
    
    PATIENT COMPLAINT (RAW DESCRIPTION):
    {json.dumps(complaints_data, indent=2)}
    
    AI SYMPTOM ANALYSIS:
    {json.dumps(complaint_analysis, indent=2)}
    
    DETAILED SYMPTOM RESPONSES:
    {json.dumps(question_responses, indent=2)}
    
    MEDICAL IMAGES/TESTS UPLOADED:
    {json.dumps(medical_images, indent=2)}

    DIAGNOSTIC REQUIREMENTS:
    1. Consider ALL symptoms, demographics, vitals, and responses as interconnected data points for ONE patient
    2. Focus heavily on CURRENT PRIMARY SYMPTOMS but correlate with ALL available data
    3. Use medical textbook knowledge to identify symptom patterns and correlations
    4. Generate EXACTLY 5-7 most likely ICD-10 codes (1 primary + 4-6 differential) with confidence levels
    5. Provide detailed medical reasoning for each diagnosis
    6. Consider differential diagnosis principles
    7. Account for age, gender, vital signs abnormalities, and symptom duration
    8. Prioritize diagnoses based on symptom severity and clinical presentation
    9. Ensure all 5-7 diagnoses are ranked by confidence (highest to lowest)

    RESPONSE FORMAT (JSON):
    {{
        "top_icd_diagnoses": [
            {{
                "rank": 1,
                "icd_code": "Primary ICD-10 code",
                "disease_name": "Primary disease name",
                "confidence_percentage": 85,
                "reasoning": "Detailed medical reasoning considering all patient data, symptom patterns, demographics, and clinical correlations",
                "supporting_symptoms": ["symptom1", "symptom2"],
                "supporting_vitals": ["vital_sign1", "vital_sign2"],
                "textbook_reference": "Medical textbook pattern or clinical guideline reference",
                "diagnosis_type": "primary"
            }},
            {{
                "rank": 2,
                "icd_code": "ICD-10 code",
                "disease_name": "Disease name",
                "confidence_percentage": 75,
                "reasoning": "Medical reasoning explaining why this diagnosis fits the patient profile",
                "supporting_symptoms": ["symptom1", "symptom2"],
                "supporting_vitals": ["vital_sign1"],
                "textbook_reference": "Clinical pattern reference",
                "exclusion_factors": "What makes this less likely than primary diagnosis",
                "diagnosis_type": "differential"
        ],
        "clinical_summary": {{
            "chief_complaint": "Primary patient concern",
            "symptom_duration": "Timeline of symptoms",
            "severity_assessment": "mild|moderate|severe|critical",
            "red_flags_identified": ["any concerning symptoms"],
            "demographic_factors": "How age/gender/history affects diagnosis",
            "vital_signs_interpretation": "Clinical significance of abnormal vitals"
        }},
        "recommendations": {{
            "immediate_actions": ["immediate care recommendations"],
            "further_testing": ["recommended additional tests"],
            "specialist_referral": "specialist type if needed",
            "monitoring_instructions": "what to watch for"
        }}
    }}

    IMPORTANT: Generate EXACTLY 5-7 ICD diagnoses in the top_icd_diagnoses array, ranked by confidence from highest to lowest. The first diagnosis should have "diagnosis_type": "primary" and the rest should have "diagnosis_type": "differential".
    Generate comprehensive, medically accurate ICD-10 diagnosis based on the complete patient presentation.
    """
    
    try:
        print(f"Making GPT-4 API call for ICD diagnosis...")
        response = call_gpt4(prompt, patient_data)
        print(f"GPT-4 response received: {len(response) if response else 0} characters")
        
        if not response or response.strip() == "":
            raise Exception("Empty response from GPT-4")
        
        # Clean the response
        if response.startswith('```json'):
            response = response[7:-3]
        elif response.startswith('```'):
            response = response[3:-3]
        
        response = response.strip()
        
        diagnosis_data = json.loads(response)
        
        session['patient_data']['diagnosis'] = {
            'icd_analysis': diagnosis_data,
            'completed_at': datetime.now().isoformat()
        }
        session['patient_data']['step_completed'] = 7  # Final step completion
        
        session.modified = True
        
        return jsonify({'success': True, 'diagnosis': diagnosis_data})
        
    except json.JSONDecodeError as e:
        print(f"JSON decode error: {str(e)}")
        print(f"Raw response: {response}")
        return jsonify({'success': False, 'error': f'Failed to parse AI response: {str(e)}'})
        
    except Exception as e:
        print(f"Error in ICD diagnosis: {str(e)}")
        return jsonify({'success': False, 'error': f'Failed to generate diagnosis: {str(e)}'})

@app.route('/upload_medical_image', methods=['POST'])
def upload_medical_image():
    if not validate_session_step(5):
        return jsonify({'success': False, 'error': 'Please complete previous steps'})
    
    if 'medical_image' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})
    
    file = request.files['medical_image']
    image_type = request.form.get('image_type', '')
    description = request.form.get('description', '')
    
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})
    
    # In a real implementation, you would save the file and store its path
    # For now, we'll just store the metadata
    if 'medical_images' not in session['patient_data']:
        session['patient_data']['medical_images'] = []
    
    session['patient_data']['medical_images'].append({
        'filename': file.filename,
        'image_type': image_type,
        'description': description,
        'uploaded_at': datetime.now().isoformat()
    })
    
    session.modified = True
    
    return jsonify({'success': True, 'message': 'Medical image uploaded successfully'})

if __name__ == '__main__':
    api_key = os.getenv('OPENAI_API_KEY')
    print(f"OpenAI API Key loaded: {'Yes' if api_key else 'No'}")
    if api_key:
        print(f"API Key starts with: {api_key[:10]}...")
    app.run(debug=True, host='0.0.0.0', port=5002)

# Report generation
@app.route('/report')
def report():
    if not validate_session_step(7):
        return redirect('/')
    
    patient_data = session['patient_data']
    return render_template('report.html', data=patient_data)

# Fallback function removed - always use LLM API for Step 3
# This ensures no hardcoded questions are ever generated

def analyze_vital_signs_for_debugging(vitals_data):
    """Debug function to help identify vital signs analysis issues"""
    analysis = []
    
    if not vitals_data:
        analysis.append("No vital signs data found")
        return analysis
    
    # Analyze each vital sign
    for key, value in vitals_data.items():
        if value and str(value).strip():
            try:
                numeric_value = float(str(value).replace('°F', '').replace('°C', '').replace('%', '').replace('mmHg', '').strip())
                analysis.append(f"{key}: {value} (numeric: {numeric_value})")
            except:
                analysis.append(f"{key}: {value} (non-numeric)")
        else:
            analysis.append(f"{key}: empty or None")
    
    return analysis

# Test route for API connectivity
@app.route('/api_test')
def api_test():
    try:
        test_response = call_gpt4("Say 'API connection successful' if you can see this message.")
        return jsonify({'success': True, 'response': test_response})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/debug_session')
def debug_session():
    """Debug endpoint to check session state"""
    try:
        patient_data = session.get('patient_data', {})
        return jsonify({
            'success': True,
            'step_completed': patient_data.get('step_completed', 0),
            'has_patient_data': 'patient_data' in session,
            'registration_complete': bool(patient_data.get('registration')),
            'vitals_complete': bool(patient_data.get('vitals')),
            'followup_complete': bool(patient_data.get('follow_up_questions', {}).get('answers')),
            'complaints_complete': bool(patient_data.get('complaints')),
            'has_complaints': 'complaints' in patient_data,
            'session_keys': list(session.keys()),
            'patient_data_keys': list(patient_data.keys()) if patient_data else []
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

# Main application code continues here
if __name__ == '__main__':
    api_key = os.getenv('OPENAI_API_KEY')
    print(f"OpenAI API Key loaded: {'Yes' if api_key else 'No'}")
    if api_key:
        print(f"API Key starts with: {api_key[:10]}...")
    app.run(debug=True, host='0.0.0.0', port=5002)
