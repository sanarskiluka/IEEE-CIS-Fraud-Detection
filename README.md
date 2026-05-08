# პროექტის სათაური: IEEE-CIS Fraud Detection - ML ექსპერიმენტები და ანალიზი

## Kaggle-ის კონკურსის მოკლე მიმოხილვა
კონკურსის მიზანია ონლაინ ტრანზაქციების მონაცემებზე დაყრდნობით თაღლითური ტრანზაქციების პროგნოზირება. მოცემულია დიდი მოცულობის მონაცემები, რომელიც დაყოფილია ტრანზაქციების (`train_transaction`) და იდენტობის (`train_identity`) ცხრილებად.

## თქვენი მიდგომა პრობლემის გადასაჭრელად
პრობლემის გადასაჭრელად სრულად გამოვიყენე `Scikit-Learn`-ის `Pipeline` არქიტექტურა. მონაცემთა დაკარგვის თავიდან ასაცილებლად გავაკეთე Transaction და Identity ბაზების Left Join.

## რეპოზიტორიის სტრუქტურა და ფაილების განმარტება
* `model_experiment_LogisticRegression.ipynb` - ლოგისტიკური რეგრესიის ექსპერიმენტი (აჩვენებს Underfitting-ს).
* `model_experiment_RandomForest.ipynb` - Random Forest მოდელის ექსპერიმენტი (აჩვენებს მკვეთრ Overfitting-ს).
* `model_experiment_XGBoost.ipynb` - XGBoost ალგორითმის ტრენინგი ჰიპერპარამეტრების ოპტიმიზაციით (საუკეთესო მოდელი), რისი საშუალებაც მომეცა, 4060RTX - ის გამო.
* `model_inference.ipynb` - MLflow Registry-დან საუკეთესო მოდელის ჩამოტვირთვა, ტესტ სეტზე პრედიქცია და submission-ის გენერაცია.
* `README.md` - ექსპერიმენტებისა და მიდგომების დეტალური აღწერა.

## Feature Engineering
Custom Transformer-ის (`FraudFeatureEngineer`) გამოყენებით გამოვყავი შემდეგ ველები:
* **დროის ცვლადები**: `TransactionDT` (დრო წამებში) გარდაიქმნა `Transaction_Hour` და `Transaction_Day` ცვლადებად, რადგან თაღლითები ხშირად აქტიურობენ დღის სპეციფიკურ მონაკვეთებში.
* **Log Transformation**: ტრანზაქციის თანხაზე (`TransactionAmt`) გამოვიყენე `np.log1p`, რათა შემემცირებინა ძლიერი Skewness (ასიმეტრიულობა).
* **კარტების კომბინაცია**: შევქმენი უნიკალური ID ბარათისთვის `card1` და `card2` სვეტების გაერთიანებით (`card1_card2_combined`).
* **ელ-ფოსტის დომენები**: `P_emaildomain` სვეტიდან ამოვიღე დომენის სუფიქსი (მაგ. 'com', 'net'), რადგან კონკრეტული დომენები უფრო რისკიანია.

### კატეგორიული ცვლადების რიცხვითში გადაყვანა
Logistic Regression-სთვის გამოვიყენე `OneHotEncoder` (`min_frequency=0.02` პარამეტრით, რათა იშვიათი კატეგორიების გამო RAM არ გადატვირთულიყო). ხეებზე დაფუძნებული მოდელებისთვის (RF, XGBoost) მეხსიერების ოპტიმიზაციის მიზნით გამოვიყენე `OrdinalEncoder` (`unknown_value=-1` პარამეტრით).

### Nan მნიშვნელობების დამუშავება
რიცხვითი ცვლადებისთვის გამოვიყენე `SimpleImputer(strategy='median')`, ხოლო კატეგორიულისთვის - `SimpleImputer(strategy='most_frequent')`.

## Cleaning მიდგომები
შეიქმნა ავტომატიზირებული კლასი `DropMissingColumns`, რომელიც `fit` ფაზაში პოულობს იმ სვეტებს, სადაც NaN მნიშვნელობების წილი 80%-ს აღემატება (Threshold=0.8) და `transform` ფაზაში შლის მათ, რითაც უსარგებლო სვეტების მოშორდება ორივე (Identity და Transaction) ცხრილის გაერთიანების შემდეგ.

## Feature Selection
* **გამოყენებული მიდგომები და მათი შეფასება**: Pipeline-ის შიგნით გამოვიყენე `SelectKBest` (`f_classif` ფუნქციით). Logistic Regression-ის შემთხვევაში ავირჩიე K=50, ხოლო XGBoost-ის შემთხვევაში ეს რიცხვი ჯერ 100-მდე, შემდეგ კი 250-მდე გავზარდე. ამან დატოვა მხოლოდ მაღალი კორელაციის მქონე ველები.

## Training
### ტესტირებული მოდელები და მათი ანალიზი
1. **Logistic Regression (Underfitting)**: ლოგისტიკურმა რეგრესიამ (Max_iter=500, class_weight='balanced') Train და Validation სეტზე აჩვენა დაბალი ROC-AUC მეტრიკა. ეს მოსალოდნელიც იყო, რადგან მოდელი ეძებს წრფივ დამოკიდებულებებს, თაღლითობის აღმოჩენა კი რთული, არაწრფივი პრობლემაა. ეს არის კლასიკური Underfitting, იმიტო რო მოდელი ზედმეტად მარტივი აღმოჩნდა.
2. **Random Forest (Overfitting)**: Random Forest მოდელის გაშვებისას განზრახ არ შევზღუდე ხის სიღრმე (`max_depth=None`). შედეგად მივიღეთ მკვეთრი Overfitting - მოდელმა სრულად დაიმახსოვრა Train სეტი (Train AUC ~0.99+), თუმცა უცხო მონაცემებზე Validation AUC საგრძნობლად დაბალი იყო.
3. **XGBoost (საუკეთესო მოდელი)**: XGBoost ალგორითმმა გამოავლინა საუკეთესო შედეგები, აბსოლუტურად აღმოფხვრა Overfitting და აჩვენა მაღალი სიზუსტე Validation სეტზე.

### Hyperparameter ოპტიმიზაციის მიდგომა
რადგან XGBoost-ის GPU-ზე ტრენინგი (`device='cuda', tree_method='hist'`), გადავწყვიტე მოდელის პარამეტრების აგრესიული ოპტიმიზაცია. გავზარდე ხეების რაოდენობა 400 დან 1500-მდე და შემდეგ 3000-მდე.(`n_estimators=3000`) და შევამცირე სწავლების სიჩქარე (`learning_rate=0.01`). ეს მიდგომა აიძულებს მოდელს ისწავლოს მცირე დეტალები. `max_depth=8`, `subsample=0.8` და `colsample_bytree=0.8` რეგულარიზაციასთან კომბინაციაში მივიღე მაქსიმალური AUC მეტრიკა Overfitting-ის გარეშე.

### საბოლოო მოდელის შერჩევის დასაბუთება
XGBoost შეირჩა საბოლოო მოდელად, რადგან იგი საუკეთესოდ უმკლავდება კატეგორიულ-რიცხვით შერეულ, დიდი მოცულობის Missing Values-ის მქონე მონაცემებს. Validation სეტზე ყველაზე მაღალი AUC Score მოგვცა.

## MLflow Tracking
* **MLflow ექსპერიმენტების ბმული**:[https://dagshub.com/lsana22/IEEE-CIS-Fraud-Detection/experiments]
* **ჩაწერილი მეტრიკების აღწერა**: თითოეული არქიტექტურისთვის შეიქმნა ცალკე ექსპერიმენტი (მაგ. `XGBoost_Training`). ექსპერიმენტებში დაყოფილ Run-ებში (Cleaning, Feature Engineering, Feature Selection, Training_and_Evaluation) დაილოგა შესაბამისი პარამეტრები (Dropped cols count, K features, selection_method, model params) და მეტრიკები (Train ROC-AUC, Validation ROC-AUC).
* **საუკეთესო მოდელის შედეგები**: XGBoost Pipeline შევინახე და დავარეგისტრირე Model Registry-ში `xgboost_model` სახელით, საიდანაც პირდაპირ ვიძახებ Inference ეტაპზე. 
  * **საბოლოო Kaggle Public Score**:[]