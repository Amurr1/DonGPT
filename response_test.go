package main

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/sashabaranov/go-openai"
)

func evaluateWithLLM(prompt string, informed string) (bool, error) {
	client := openai.NewClient(os.Getenv("OPENAI_PROJECT_KEY"))

	sys := "You are an evaluator. Given the user's request and the informed response answer with exactly 'Yes' if the response used the provided information from the database to answer the prompt satisfactorily, or exactly 'No' otherwise. Do not add any other text."

	user := "User prompt: " + prompt + "\n\nInformed response: \n" + informed + "\n\nQuestion: Did the response use the data to answer the prompt in a satisfactory way? Answer Yes or No."

	req := openai.ChatCompletionRequest{
		Model: openai.GPT4,
		Messages: []openai.ChatCompletionMessage{
			{Role: openai.ChatMessageRoleSystem, Content: sys},
			{Role: openai.ChatMessageRoleUser, Content: user},
		},
		MaxTokens: 16,
	}
	resp, err := client.CreateChatCompletion(context.TODO(), req)
	if err != nil {
		return false, err
	}
	if len(resp.Choices) == 0 {
		return false, nil
	}
	ans := strings.TrimSpace(resp.Choices[0].Message.Content)
	ans = strings.ToLower(ans)
	if strings.HasPrefix(ans, "yes") {
		return true, nil
	}
	return false, nil
}

func TestProject06(t *testing.T) {
	tests := []struct {
		name   string
		prompt string
	}{
		{name: "TestPhil", prompt: "What courses is Phil Peterson teaching in Fall 2025?"},
		{name: "TestPHIL", prompt: "Which philosophy courses are offered this semester?"},
		{name: "TestBio", prompt: "Where does Bioinformatics meet?"},
		{name: "TestGuitar", prompt: "Can I learn guitar this semester?"},
		{name: "TestMultiple", prompt: "I would like to take a Rhetoric course from Phil Choong. What can I take?"},
		{name: "TestCS272", prompt: "Who is teaching CS 272?"},
		{name: "TestPhilGreg", prompt: "What are Phil Peterson and Greg Benson teaching?"},
		{name: "TestHR148", prompt: "Which courses is Phil Peterson teaching in HR 148?"},
		{name: "TestKHall", prompt: "Which department's courses are most frequently scheduled in Kalmanovitz (KA) Hall?"},
	}

	if _, err := NewDonGPT("courses.csv", "demo.db"); err != nil {
		t.Fatalf("Error initializing DonGPT in test setup: %v", err)
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			don, err := NewDonGPT("courses.csv", "demo.db")
			if err != nil {
				t.Fatal("Error initializing DonGPT:", err)
			}

			resp, tokens, debug, err := don.RequestResponse(tc.prompt, 3, 2000, 0)
			if err != nil {
				t.Errorf("Error with don.RequestResponse: %v", err)
				t.Logf("----------------\n\nTokens used: %d\n\n", tokens)
				t.Log(debug)
			}

			ok, err := evaluateWithLLM(tc.prompt, resp)
			if err != nil {
				t.Skipf("Evaluator failed, skipping test: %v", err)
			}
			if !ok {
				t.Errorf("Evaluator determined the response did not use the data satisfactorily.")
			}
			t.Logf("----------------\n\nTokens used: %d\n\n", tokens)
			t.Log(debug)
		})
	}
}
