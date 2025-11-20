package main

import (
	"flag"
	"fmt"
	"os"
	"time"
)

func main() {
	// Create configuration arguments
	csv_path := flag.String("csv", "courses.csv", "path to courses CSV")
	vdb_path := flag.String("vdb", "demo.db", "path to vector DB file to create")
	flag.Parse()

	// Initialize DonGPT
	fmt.Println("Initializing DonGPT...")
	start := time.Now()
	don, err := NewDonGPT(*csv_path, *vdb_path)
	if err != nil {
		fmt.Printf("NewDonGPT error: %v\n", err)
		os.Exit(1)
	}
	elapsed := time.Since(start)
	fmt.Printf("DonGPT successfully initialized (took %s)\n", elapsed)

	// Main program loop
	don.StartChat(16, 2000, true)
}
