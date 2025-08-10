#!/usr/bin/env python3
"""
Debug session for CARE diagnostics application
Testing step 4 to step 5 transition issue
"""

import requests
import json

def test_step5_access():
    """Test if step 5 can be accessed after completing step 4"""
    
    # Base URL for the application
    base_url = "http://127.0.0.1:5000"
    
    print("Testing Step 5 access after Step 4 completion...")
    print("=" * 50)
    
    # Create a session to maintain cookies
    session = requests.Session()
    
    try:
        # Step 1: Access home page to initialize session
        print("1. Accessing home page...")
        response = session.get(f"{base_url}/")
        print(f"   Status: {response.status_code}")
        
        # Step 2: Try to access step 5 directly (should redirect)
        print("2. Trying to access step 5 without completing previous steps...")
        response = session.get(f"{base_url}/step5")
        print(f"   Status: {response.status_code}")
        print(f"   Final URL: {response.url}")
        
        # Step 3: Complete step 1 (registration)
        print("3. Completing step 1 (registration)...")
        registration_data = {
            'first_name': 'John',
            'last_name': 'Doe',
            'age': '30',
            'gender': 'male',
            'phone': '1234567890',
            'emergency_contact': '0987654321'
        }
        response = session.post(f"{base_url}/save_registration", data=registration_data)
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"   Response: {result}")
        
        # Step 4: Complete step 2 (vitals)
        print("4. Completing step 2 (vitals)...")
        vitals_data = {
            'temperature': '98.6',
            'blood_pressure_systolic': '120',
            'blood_pressure_diastolic': '80',
            'heart_rate': '72',
            'respiratory_rate': '16',
            'oxygen_saturation': '98'
        }
        response = session.post(f"{base_url}/save_vitals", data=vitals_data)
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"   Response: {result}")
        
        # Step 5: Complete step 3 (follow-up questions)
        print("5. Completing step 3 (follow-up questions)...")
        response = session.post(f"{base_url}/generate_followup_questions")
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"   Response: Success={result.get('success')}")
            # Save some dummy responses
            if result.get('success'):
                followup_responses = {"question_1": "No", "question_2": "Yes"}
                response = session.post(f"{base_url}/save_followup_answers", 
                                      json={'responses': followup_responses})
                print(f"   Follow-up responses saved: {response.status_code}")
        
        # Step 6: Complete step 4 (complaints)
        print("6. Completing step 4 (complaints)...")
        complaint_data = {
            'complaint_text': 'I have been experiencing headache and nausea for the past 2 days. The headache is severe and throbbing.'
        }
        response = session.post(f"{base_url}/save_complaints", data=complaint_data)
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"   Response: Success={result.get('success')}")
        
        # Step 7: Try to access step 5 now
        print("7. Accessing step 5 after completing all previous steps...")
        response = session.get(f"{base_url}/step5")
        print(f"   Status: {response.status_code}")
        print(f"   Final URL: {response.url}")
        if response.status_code == 200:
            print("   ✓ Step 5 is accessible!")
        else:
            print("   ✗ Step 5 is still not accessible!")
        
        # Step 8: Test the analyze_complaints endpoint
        print("8. Testing analyze_complaints endpoint...")
        response = session.post(f"{base_url}/analyze_complaints")
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"   Response: Success={result.get('success')}")
            if not result.get('success'):
                print(f"   Error: {result.get('error')}")
            else:
                # Check if we got actual analysis data
                analysis = result.get('analysis', {})
                print(f"   Analysis keys: {list(analysis.keys()) if analysis else 'None'}")
                if analysis:
                    print(f"   Complaint labels: {len(analysis.get('complaint_labels', []))}")
                    print(f"   Feature matrix: {len(analysis.get('feature_label_matrix', []))}")
                    print(f"   Questions: {len(analysis.get('correlated_questions', []))}")
                    if result.get('fallback'):
                        print("   ⚠️  Using fallback analysis (GPT-4 call failed)")
                    else:
                        print("   ✓ Got real GPT-4 analysis")
        else:
            print(f"   HTTP Error: {response.status_code}")
            print(f"   Response: {response.text[:200]}...")
            
    except Exception as e:
        print(f"Error during testing: {str(e)}")
        
    print("\nTesting completed.")

if __name__ == "__main__":
    test_step5_access()
