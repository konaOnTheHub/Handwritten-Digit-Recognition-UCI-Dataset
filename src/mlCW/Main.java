package mlCW;

import java.io.File;
import java.io.FileNotFoundException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.Scanner;

public class Main {

	// Digit class
	public static class Digit {
		public double[] features;
		public int number;

		// Constructor
		public Digit(double[] features, int number) {
			this.features = features;
			this.number = number;
		}
	}

	public static class Neighbour {
		double distance;
		int number;
		
		//Constructor
		public Neighbour(double distance, int number) {
			this.distance = distance;
			this.number = number;
		}
	}

	public static class KNearestNeighbour {
		private int k;
		private List<Digit> trainingData;

		public KNearestNeighbour(int k, List<Digit> trainingData) {
			this.k = k;
			this.trainingData = trainingData;
		}

		public int predict(double[] testFeatures) {
			//Compute distance between testDigit's features and all training digits' features
			List<Neighbour> distances = new ArrayList<>();
			for (Digit d : trainingData) {
				double distance = euclidianDistance(testFeatures, d.features);
				distances.add(new Neighbour(distance, d.number));
			}
			//Sort distances array by its Neighbour.distance attribute in ascending order
			distances.sort((n1, n2) -> Double.compare(n1.distance, n2.distance));
			
			//Get the first K number(s) in the now sorted distances. (Nearest Neighbours)
			List<Integer> nearestNeighbours = new ArrayList<>();
			for (int i = 0; i < k; i++) {
				nearestNeighbours.add(distances.get(i).number);
			}
			//Get the most common number in nearestNeighbours (If all are different result choose the one with the closest distance)
			int bestNumber = 0;
			int highestCount = 0;
			for (int x : nearestNeighbours) {
				int count = 0;
				for (int y : nearestNeighbours) {
					if (x == y) {
						count += 1;
					}
				}
				if (count > highestCount) {
					highestCount = count;
					bestNumber = x;
				}
			}
			return bestNumber;
		}
		public int weightedPredict(double[] testFeatures) {
			//Compute distance between testDigit's features and all training digits' features
			List<Neighbour> distances = new ArrayList<>();
			for (Digit d : trainingData) {
				double distance = euclidianDistance(testFeatures, d.features);
				distances.add(new Neighbour(distance, d.number));
			}
			//Sort distances array by its Neighbour.distance attribute in ascending order
			distances.sort((n1, n2) -> Double.compare(n1.distance, n2.distance));
			
			//Initialise weight structure
			double[] digitWeights = new double[10];
			
			//For k closest
			for (int i = 0; i < k; i++) {
				double dist = distances.get(i).distance;
				int number = distances.get(i).number;
				double alpha = 1.0;
				double weight = Math.exp(-alpha * dist);
				digitWeights[number] += weight;
			}
			
			//Find digit with the highest weight
			int bestDigit = 0;
			double bestWeight = digitWeights[0];
			
			for (int i = 0; i < digitWeights.length; i++) {
				if (digitWeights[i] > bestWeight) {
					bestWeight = digitWeights[i];
					bestDigit = i;
				}
			}
			return bestDigit;
		}
		private double euclidianDistance(double[] testFeatures, double[] trainingFeatures) {
			double sum = 0;
			for(int i = 0; i < testFeatures.length; i++) {
				double diff = testFeatures[i] - trainingFeatures[i];
				sum += diff * diff;
			}
			return Math.sqrt(sum);
			
		}
	}
	
	//Code for MLP
	
	public static class Matrix {
		public int rows;
		public int columns;
		public double[][] matrix;
		
		
		public Matrix(int rows,int columns) {
			this.rows = rows;
			this.columns = columns;
			this.matrix = new double[rows][columns];
		}
		//Dot product multiplication
		public static double[] multiply(Matrix weightMatrix, double[] inputVector) {
			if (weightMatrix.columns != inputVector.length) {
				throw new IllegalArgumentException("Weight columns must match the number of elements of inputVector");
			}
			double[] result = new double[weightMatrix.rows];
			//For every row in weightmatrix
			for (int i = 0; i < weightMatrix.rows; i++) {
				//Reset sum
				double sum = 0;
				//For every column in weightmatrix
				for (int j = 0; j < weightMatrix.columns; j++) {
					//Add to sum the weight row [i] column [j] * inputValue row[j]
					sum += weightMatrix.matrix[i][j] * inputVector[j];
				}
				//Make result row[i] the sum
				//Each i in result is the value assigned to a perceptron
				result[i] = sum;
			}
			return result;
		}
		//Element-wise multiplication of two vectors. Returns a vector of the same size
		public static double[] multiplyElementWise(double[] a, double[] b) {
			double[] result = new double[a.length];
			for (int i = 0; i < a.length; i++) {
				result[i] = a[i] * b[i];
			}
			return result;
		}
		//Outer product of two vectors. Returns a matrix
		public static Matrix outerProduct(double[] a, double[] b) {
			Matrix result = new Matrix(a.length, b.length);
			for (int i = 0; i < a.length; i++) {
				for (int j = 0; j < b.length; j++) {
					result.matrix[i][j] = a[i] * b[j];
				}
			}
			return result;
		}
		//Multiple all vector elements by a single value.
		public static double[] scale(double[] v, double s) {
			double[] result = new double[v.length];
			for (int i = 0; i < v.length; i++) {
				result[i] = v[i] * s;
			}
			return result;
		}
		//Add two vectors together a+b. Returns a vector [a+b,...]
		public static double[] add(double[] a, double[] b) {
			double[] result = new double[a.length];
			for (int i = 0; i < a.length; i++) {
				result[i] = a[i] + b[i];
			}
			return result;
		}
		//Add two matrices together
		public static Matrix add(Matrix A, Matrix B) {
		    if (A.rows != B.rows || A.columns != B.columns) {
		        throw new IllegalArgumentException("Matrix sizes must match");
		    }
		    Matrix result = new Matrix(A.rows, A.columns);
		    for (int i = 0; i < A.rows; i++) {
		        for (int j = 0; j < A.columns; j++) {
		            result.matrix[i][j] = A.matrix[i][j] + B.matrix[i][j];
		        }
		    }
		    return result;
		}
		//Subtract two vectors a-b
		public static double[] subtract(double[] a, double[] b) {
			double[] result = new double[a.length];
			for (int i = 0; i < a.length; i++) {
				result[i] = a[i] - b[i];
			}
			return result;
		}
		
		//Transpose matrix. Rows become columns and columns become rows. Returns a matrix.
		public static Matrix transpose(Matrix a) {
			Matrix result = new Matrix(a.columns, a.rows);
			for (int i = 0; i < a.rows; i++) {
				for (int j = 0; j < a.columns; j++) {
					result.matrix[j][i] = a.matrix[i][j];
				}
			}
			return result;
		};
		//Randomize values of a matrix it is used to randomize weights
		public void randomize() {
			Random rand = new Random(42); //Fixed seed for constant results
			for(int i = 0; i < this.rows; i++) {
				for (int j = 0; j <  this.columns; j++) {
					this.matrix[i][j] = rand.nextDouble() * 0.2 - 0.1;
				}
			}
		};
	}
	public static class NeuralNetwork{
		private int inputNodes;
		private int hiddenNodes;
		private int outputNodes;
		private double[] biasInputHidden;
		private double[] biasHiddenOutput;
		private double learningRate;
		
		private Matrix weightsInputHidden;
		private Matrix weightsHiddenOutput;
		
		//Constructor
		public NeuralNetwork(int input,int hidden,int output) {
			this.inputNodes = input;
			this.hiddenNodes = hidden;
			this.outputNodes = output;
			
			//Initialise learning rate
			this.learningRate = 0.045;
		
			//Create new matrices based on values of input, hidden and output
			//Matrix shape is [num_neurons][number of inputs]
			this.weightsInputHidden = new Matrix(hiddenNodes, inputNodes);
			weightsInputHidden.randomize();
			this.weightsHiddenOutput = new Matrix(outputNodes, hiddenNodes);
			weightsHiddenOutput.randomize();
			
			//Initialise biases to 0.0
			biasInputHidden = new double[hiddenNodes];
			biasHiddenOutput = new double[outputNodes];
		}
		
		private double[] feedForward(double[] inputVector) {
			//Apply weights <dotProduct> inputVector
			double[] hidden = Matrix.multiply(weightsInputHidden, inputVector);
			//Add biases to hidden
			hidden = Matrix.add(hidden, biasInputHidden);
			
			//Apply sigmoid activation function to hidden nodes
			hidden = sigmoid(hidden);
			
			//Do the same for output nodes with the hidden nodes as the new input
			
			//Apply weights <dotProduct> hidden
			double[] output = Matrix.multiply(weightsHiddenOutput, hidden);
			// Add output's biases to output
			output = Matrix.add(output, biasHiddenOutput);
			//Apply sigmoid activation function to output nodes' value
			return sigmoid(output);
		}
		public void train(double[] inputs, double[] targets) {
			//FEEDFORWARD
			double[] hidden = Matrix.multiply(weightsInputHidden, inputs);
			//Add biases to hidden
			hidden = Matrix.add(hidden, biasInputHidden);
			
			//Apply sigmoid activation function to hidden nodes
			hidden = sigmoid(hidden);
			
			//Do the same for output nodes with the hidden nodes as the new input
			
			//Apply weights <dotProduct> hidden
			double[] output = Matrix.multiply(weightsHiddenOutput, hidden);
			// Add output's biases to output
			output = Matrix.add(output, biasHiddenOutput);
			//Apply sigmoid activation function to output nodes' value
			output = sigmoid(output);
			
			//BACKPROP
			//Calculate output errors
			//ERRORS = Targets - Outputs
			double[] output_errors = Matrix.subtract(targets, output);
		
			//Calculate output gradient output_errors * derivative sigmoid of output
			double[] outputGradient = Matrix.multiplyElementWise(output_errors, derivativeSigmoid(output));
			//Scale it by learning rate
			outputGradient = Matrix.scale(outputGradient, learningRate);
			
			//Calculate hidden to output deltas
			Matrix deltaHiddenOutput = Matrix.outerProduct(outputGradient, hidden);
			Matrix weightsHiddenOutput_t = Matrix.transpose(this.weightsHiddenOutput);
			//Add the delta hidden output weights to the current weights
			weightsHiddenOutput = Matrix.add(weightsHiddenOutput, deltaHiddenOutput);
			//Add gradient to bias
			biasHiddenOutput = Matrix.add(biasHiddenOutput, outputGradient);
			
			
			
			//Calculate hidden layer errors
			double[] hidden_errors = Matrix.multiply(weightsHiddenOutput_t, outputGradient);
			
			//Calculate hidden gradient
			double[] hiddenGradient = Matrix.multiplyElementWise(hidden_errors, derivativeSigmoid(hidden));
			//Apply learning rate
			hiddenGradient = Matrix.scale(hiddenGradient, learningRate);
			
			//Calculate input to hidden deltas
			Matrix deltaInputHidden = Matrix.outerProduct(hiddenGradient, inputs);
			
			//Update input to hidden weights
			weightsInputHidden = Matrix.add(weightsInputHidden, deltaInputHidden);
			//Add gradient to bias
			biasInputHidden = Matrix.add(biasInputHidden, hiddenGradient);
			
		}
		//Sigmoid activation function
		private static double[] sigmoid(double[] arr) {
			double[] result = new double[arr.length]; 
			for (int i = 0; i < arr.length; i++) {
				result[i] = 1 / (1 + Math.exp(-(arr[i])));
			}
			return result;
		}
		//Assumes value has already been sigmoided 
		private static double[] derivativeSigmoid(double[] arr) {
			double[] result = new double[arr.length];
			for (int i = 0; i < arr.length; i++) {
				result[i] = arr[i] * (1 - arr[i]);
			}
			return result;
		}
		
		//Get the neuron with the highest activation and returns its index
		public int getHighest(double[] arr) {
			int index = 0;
			double highest = arr[0];
			for (int i = 1; i < arr.length; i++) {
				if (arr[i] > highest) {
					highest = arr[i];
					index = i;
				}
			}
			return index;
		}
		public double[] oneHot(int label) {
			//When initialising an array all elements are 0s 
			double[] vector = new double[10];
			//Only set the element at index of the number we want to train for to 1
			vector[label] = 1.0;
			return vector;
		}
	}
	
	//Load CSV into an array of digit objects
		private static List<Digit> loadCSV(String path) throws FileNotFoundException {
			List<Digit> data = new ArrayList<>();
			File myObj = new File(path);
			Scanner myReader = new Scanner(myObj);
			while (myReader.hasNextLine()) {
				String line = myReader.nextLine();
				String[] parts = line.split(",");
				double[] features = new double[parts.length - 1];
				for (int i = 0; i < parts.length - 1; i++) {
					features[i] = Double.parseDouble(parts[i]);
				}
				int number = Integer.parseInt(parts[parts.length - 1]);
				data.add(new Digit(features, number));
			}
			myReader.close();
			return data;
		}
		//Method that prints the confusion matrix
		private static void printConfusionMatrix(Matrix matrix) {
			System.out.println("Confusion Matrix:");
			for (int i = 0; i < matrix.rows; i++) {
			    for (int j = 0; j < matrix.columns; j++) {
			        System.out.print((int)matrix.matrix[i][j] + "\t");
			    }
			    System.out.println();
			}
		}
		//Method that runs standard KNN
		private static void runTestKnn(List<Digit> train, List<Digit> test, int k) {
			//Instantiate knn object with k, and the training dataset
			KNearestNeighbour knn = new KNearestNeighbour(k, train);
			int correct = 0;
			//Instantiate  a matrix object for confusion matrix
			Matrix confusionMatrix = new Matrix(10,10);
			//For every digit in test
			for (Digit d : test) {
				//Use knn.predict to predict test digit d.
				int prediction = knn.predict(d.features);
				//Rows are the actual number whereas columns are the prediction
				//Increment d.number row at prediction column
				confusionMatrix.matrix[d.number][prediction]++;
				//Increment correct if prediction is correct
				if (prediction == d.number) {
					correct += 1;
				}
			}
			//Output results
			printConfusionMatrix(confusionMatrix);
			double accuracy = ((double) correct / test.size()) * 100;
			System.out.println("Accuracy: " + accuracy);
		}
		
		private static void runTestWeightedKnn(List<Digit> train, List<Digit> test, int k) {
			KNearestNeighbour knn = new KNearestNeighbour(k, train);
			int correct = 0;
			Matrix confusionMatrix = new Matrix(10,10);
			for (Digit d : test) {
				//Call the weighted predict function instead to predict test digit d
				int prediction = knn.weightedPredict(d.features);
				//Increment d.number row at prediction column
				confusionMatrix.matrix[d.number][prediction]++;
				if (prediction == d.number) {
					correct += 1;
				}
			}
			//Output results
			printConfusionMatrix(confusionMatrix);
			double accuracy = ((double) correct / test.size()) * 100;
			System.out.println("Accuracy: " + accuracy);
		}
		
		private static void runTestMlp(List<Digit> train, List<Digit> test, int hiddenNodes, int epochs) {
			//Make the input nodes length to the amount of features
			int inputNodes = train.get(0).features.length;
			//This is a constant 10 as with digits there are only 10 outputs
			int outputNodes = 10;
			
			//Instantiate the neural network class with given input, hidden and output nodes
			NeuralNetwork nn = new NeuralNetwork(inputNodes, hiddenNodes, outputNodes);
			//For the amount of epochs specified
			for(int e = 0; e < epochs; e++) {
				//Shuffle train digits with every epoch. It is said to improve learning
				Collections.shuffle(train);
				//Train NN 
				for (Digit d : train) {
					nn.train(d.features, nn.oneHot(d.number));
				}
			}
			
			int correct = 0;
			Matrix confusionMatrix = new Matrix(10,10);
			//For every test digit
			for (Digit d : test) {
				//Apply feedforward to its features
				double[] output = nn.feedForward(d.features);
				//Using getHighest function grab the index of the neuron that fired the most
				int prediction = nn.getHighest(output);
				confusionMatrix.matrix[d.number][prediction]++;
				if (prediction == d.number) {
					correct+= 1;
				}
				
			}
			//Output results
			printConfusionMatrix(confusionMatrix);
			double accuracy = ((double) correct / test.size()) * 100;
			System.out.println("Accuracy: " + accuracy);
		}


	public static void main(String[] args) {
		try {
			List<Digit> dataSet1 = loadCSV("dataSet1.csv");
			List<Digit> dataSet2 = loadCSV("dataSet2.csv");
			//Run two fold with regular KNN
			//Fold 1
			System.out.println("Running Fold 1 with KNN (Training on set1, testing on set 2)");
			runTestKnn(dataSet1, dataSet2, 9);
			//Fold 2
			System.out.println("Running Fold 2 with KNN (Training on set 2, testing on set 1)");
			runTestKnn(dataSet2, dataSet1, 9);
			System.out.println("-----------------------------------------------------");
			//Run two fold with weighted KNN
			//Fold 1
			System.out.println("Running Fold 1 with weighted KNN (Training on set1, testing on set 2)");
			runTestWeightedKnn(dataSet1, dataSet2, 9);
			//Fold 2
			System.out.println("Running Fold 2 with weighted KNN (Training on set 2, testing on set 1)");
			runTestWeightedKnn(dataSet2, dataSet1, 9);
			System.out.println("-----------------------------------------------------");
			//Run two fold with MLP
			//Fold 1
			System.out.println("Running Fold 1 with MLP (Training on set 1, testing on set 2)");
			runTestMlp(dataSet1, dataSet2, 256, 500);
			//Fold 2
			System.out.println("Running Fold 2 with MLP (Training on set 2, testing on set1)");
			runTestMlp(dataSet2, dataSet1, 256, 500);
			
		} catch (FileNotFoundException e) {
			System.err.println("Error loading datasets");
		}

	}

}
