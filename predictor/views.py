
from django.shortcuts import render
from .ml_model import predict_price, get_feature_columns, load_and_train_model

# Load model on startup (optional but good for performance)
load_and_train_model()

def home(request):
    columns = get_feature_columns()
    prediction = None
    input_values = {}
    
    if request.method == 'POST':
        # unexpected inputs could occur
        try:
            # Gather input from form
            input_list = []
            for col in columns:
                val = float(request.POST.get(col, 0.0))
                input_list.append(val)
                input_values[col] = val
            
            prediction = predict_price(input_list)
        except Exception as e:
            print(f"Error during prediction: {e}")
            
    return render(request, 'index.html', {
        'columns': columns,
        'prediction': prediction,
        'input_values': input_values
    })
