package main

import (
	"context"
	"database/sql"
	"encoding/csv"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	sqlite_vec "github.com/asg017/sqlite-vec-go-bindings/cgo"
	_ "github.com/mattn/go-sqlite3"
	"github.com/sashabaranov/go-openai"
)

// -------- Constructor -------- //

type VectorDB struct {
	db_path string
	vdb     *sql.DB
	rdb     *sql.DB
	client  *openai.Client
}

func NewVectorDB(csv_path string, db_path string) (*VectorDB, error) {
	// If database already exists, open it and return
	if _, err := os.Stat(db_path); err == nil {
		rdb, err := sql.Open("sqlite3", db_path)
		if err != nil {
			return nil, err
		}
		sqlite_vec.Auto()
		vdb, err := sql.Open("sqlite3", db_path)
		if err != nil {
			return nil, err
		}
		v := &VectorDB{
			db_path: db_path,
			vdb:     vdb,
			rdb:     rdb,
			client:  openai.NewClient(os.Getenv("OPENAI_PROJECT_KEY")),
		}
		return v, nil
	}

	// Create database
	rdb, err := sql.Open("sqlite3", db_path)
	if err != nil {
		return nil, err
	}
	sqlite_vec.Auto()
	vdb, err := sql.Open("sqlite3", db_path)
	if err != nil {
		return nil, err
	}

	// Create a SQLite virtual table using the vector extension
	_, err = vdb.Exec(`
		PRAGMA foreign_keys=ON;
		BEGIN TRANSACTION;
		CREATE VIRTUAL TABLE IF NOT EXISTS course_titles USING vec0(
			id INTEGER PRIMARY KEY,
			text TEXT UNIQUE,
			embedding FLOAT[3072]
		);
		CREATE VIRTUAL TABLE IF NOT EXISTS instructors USING vec0(
			id INTEGER PRIMARY KEY,
			text TEXT UNIQUE,
			embedding FLOAT[3072]
		);
		CREATE VIRTUAL TABLE IF NOT EXISTS departments USING vec0(
			id INTEGER PRIMARY KEY,
			text TEXT UNIQUE,
			embedding FLOAT[3072]
		);
		CREATE VIRTUAL TABLE IF NOT EXISTS locations USING vec0(
			id INTEGER PRIMARY KEY,
			text TEXT UNIQUE,
			embedding FLOAT[3072]
		);
		CREATE VIRTUAL TABLE IF NOT EXISTS abriv_locations USING vec0(
			id INTEGER PRIMARY KEY,
			text TEXT UNIQUE,
			embedding FLOAT[3072]
		);
		CREATE TABLE IF NOT EXISTS csvrows(
			id INTEGER PRIMARY KEY,
			text TEXT UNIQUE,
			course_title_id INTEGER,
			instructor_id INTEGER,
			department_id INTEGER,
			location_id INTEGER,
			abriv_location_id INTEGER,
			FOREIGN KEY(course_title_id) REFERENCES course_titles(id),
			FOREIGN KEY(instructor_id) REFERENCES instructors(id),
			FOREIGN KEY(department_id) REFERENCES departments(id),
			FOREIGN KEY(location_id) REFERENCES locations(id),
			FOREIGN KEY(abriv_location_id) REFERENCES abriv_locations(id)
		);
		COMMIT;
	`)
	if err != nil {
		return nil, err
	}

	this := &VectorDB{
		db_path: db_path,
		vdb:     vdb,
		rdb:     rdb,
		client:  openai.NewClient(os.Getenv("OPENAI_PROJECT_KEY")),
	}

	err = this.buildFromCSV(csv_path)
	if err != nil {
		return nil, err
	}
	return this, nil
}

// -------- Public Methods -------- //

func (v *VectorDB) Query(table string, text string, target string, limit uint) ([]string, error) {
	// Check table name and create query texts
	if err := v.checkTableName(table); err != nil {
		return nil, err
	}
	if table == "abriv_locations" {
		limit = 1
	}
	embed_query_text := fmt.Sprintf("SELECT id FROM %s WHERE embedding MATCH ? ORDER BY distance LIMIT %d;", table, int(limit))

	// Check target
	err := v.checkTableName(target)
	if err != nil && target != "all" {
		return nil, fmt.Errorf("error: invalid target name")
	}

	// Create embedding for query text (createEmbeddings returns a map[text]embedding)
	embed_map, err := v.createEmbeddings([]string{text})
	if err != nil {
		return nil, err
	}
	embed_prompt := embed_map[text]

	// Find ids for query's top matches
	table_ids := []int{}
	rows, err := v.vdb.Query(embed_query_text, embed_prompt)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	for rows.Next() {
		var table_id int
		err := rows.Scan(&table_id)
		if err != nil {
			return nil, err
		}
		table_ids = append(table_ids, table_id)
	}

	// Find and return hints
	if target == "all" {
		return v.getCSVRows(table_ids, table)
	} else {
		return v.getTargetRows(table_ids, table, target)
	}
}

// -------- Private Methods -------- //

func (v *VectorDB) getTargetRows(table_ids []int, table string, target string) ([]string, error) {
	// Start transaction
	tx, err := v.vdb.Begin()
	if err != nil {
		return nil, err
	}
	defer tx.Commit()

	// Create query text
	table_id_text := table[:len(table)-1] + "_id"
	target_id_text := target[:len(target)-1] + "_id"
	target_query_text := fmt.Sprintf("SELECT %s FROM csvrows WHERE %s = ?;", target_id_text, table_id_text)

	// Find courses with given ids
	shortcut := target == table
	m := make(map[string]int)
	for _, id := range table_ids {
		// Get plain text for table id
		table_text, err := v.idToName(table, id, tx)
		if err != nil {
			return nil, err
		}

		// If the target is the same as the table, end early
		if shortcut {
			m[table_text]++
			continue
		}

		// Get course rows containing table_id
		rows, err := tx.Query(target_query_text, id)
		if err != nil {
			return nil, err
		}
		defer rows.Close()

		// Loop through all the rows and fill in a Course type with the info
		for rows.Next() {
			// Get ids
			var target_id int
			err := rows.Scan(&target_id)
			if err != nil {
				return nil, err
			}

			// Get plain text from ids
			target_text, err := v.idToName(target, target_id, tx)
			if err != nil {
				return nil, err
			}

			// Add course to map
			var result strings.Builder
			result.WriteString(target_text)
			result.WriteString(",")
			result.WriteString(table_text)
			m[result.String()]++
		}
	}

	// Convert map to slice and return
	results := []string{}
	for hit, count := range m {
		results = append(results, fmt.Sprintf("%d: %s", count, hit))
	}
	return results, nil
}

func (v *VectorDB) getCSVRows(table_ids []int, table string) ([]string, error) {
	// Create query text
	table_id_text := table[:len(table)-1] + "_id"
	csv_query_text := fmt.Sprintf("SELECT text FROM csvrows WHERE %s = ?;", table_id_text)

	// Find courses with given ids
	m := make(map[string]struct{})
	for _, id := range table_ids {
		// Get course rows containing table_id
		rows, err := v.rdb.Query(csv_query_text, id)
		if err != nil {
			return nil, err
		}
		defer rows.Close()

		// Loop through all the rows and fill in a Course type with the info
		for rows.Next() {
			var row string
			err := rows.Scan(&row)
			if err != nil {
				return nil, err
			}

			// Add course to map
			m[row] = struct{}{}
		}
	}

	// Convert map to slice and return
	results := []string{}
	for result := range m {
		results = append(results, result)
	}
	return results, nil
}

func (v *VectorDB) createEmbeddings(text []string) (map[string][]byte, error) {
	req := openai.EmbeddingRequest{
		Input: text,
		Model: openai.LargeEmbedding3,
	}

	resp, err := v.client.CreateEmbeddings(context.TODO(), req)
	if err != nil {
		return nil, err
	}

	// Create a map to store embeddings for each input text
	embeddings := make(map[string][]byte)
	for i, item := range resp.Data {
		embed, err := sqlite_vec.SerializeFloat32(item.Embedding)
		if err != nil {
			return nil, err
		}
		embeddings[text[i]] = embed
	}
	return embeddings, nil
}

func (v *VectorDB) checkTableName(table string) error {
	ok := slices.Contains([]string{"course_titles", "instructors", "departments", "locations", "abriv_locations"}, table)
	if !ok {
		return fmt.Errorf("invalid table name: %q", table)
	}
	return nil
}

func (v *VectorDB) idToName(table string, id int, tx *sql.Tx) (string, error) {
	query_text := fmt.Sprintf("SELECT text FROM %s WHERE id = ?", table)
	texts, err := tx.Query(query_text, id)
	if err != nil {
		return "", err
	}
	defer texts.Close()
	var text string
	if texts.Next() {
		err = texts.Scan(&text)
		if err != nil {
			return "", err
		}
	} else {
		return "", sql.ErrNoRows
	}
	return text, nil
}

func (v *VectorDB) addItems(table string, texts map[string]struct{}) error {
	// Check table name
	if err := v.checkTableName(table); err != nil {
		return err
	}
	insert := fmt.Sprintf("INSERT INTO %s(text, embedding) VALUES(?, ?)", table)

	// Start a transaction and prepare insert statement
	tx, err := v.vdb.Begin()
	if err != nil {
		return err
	}
	prepared, err := tx.Prepare(insert)
	if err != nil {
		tx.Rollback()
		return err
	}
	defer prepared.Close()

	// Create embeddings for all texts in batch
	texts_slice := []string{}
	for text := range texts {
		texts_slice = append(texts_slice, text)
	}
	embeddings, err := v.createEmbeddings(texts_slice)
	if err != nil {
		return err
	}

	// Execute the prepared statement for each text
	for _, text := range texts_slice {
		embedding := embeddings[text]
		if _, err := prepared.Exec(text, embedding); err != nil {
			tx.Rollback()
			return err
		}
	}

	// Commit the transaction
	if err := tx.Commit(); err != nil {
		return err
	}

	return nil
}

func (v *VectorDB) addCSVRows(rows map[string]struct {
	course_title   string
	instructor     string
	department     string
	location       string
	abriv_location string
}) error {
	insert := "INSERT INTO csvrows(text, course_title_id, instructor_id, department_id, location_id, abriv_location_id) VALUES(?, ?, ?, ?, ?, ?)"

	// Start a transaction and create prepared statement
	tx, err := v.rdb.Begin()
	if err != nil {
		return err
	}
	prepared, err := tx.Prepare(insert)
	if err != nil {
		tx.Rollback()
		return err
	}
	defer prepared.Close()

	// For each csv row, resolve referenced names using the transactional connection
	for row, ids := range rows {
		var course_title_id, instructor_id, department_id, location_id, abriv_location_id int

		if err := tx.QueryRow("SELECT id FROM course_titles WHERE text = ?", ids.course_title).Scan(&course_title_id); err != nil {
			tx.Rollback()
			return err
		}
		if err := tx.QueryRow("SELECT id FROM instructors WHERE text = ?", ids.instructor).Scan(&instructor_id); err != nil {
			tx.Rollback()
			return err
		}
		if err := tx.QueryRow("SELECT id FROM departments WHERE text = ?", ids.department).Scan(&department_id); err != nil {
			tx.Rollback()
			return err
		}
		if err := tx.QueryRow("SELECT id FROM locations WHERE text = ?", ids.location).Scan(&location_id); err != nil {
			tx.Rollback()
			return err
		}
		if err := tx.QueryRow("SELECT id FROM abriv_locations WHERE text = ?", ids.abriv_location).Scan(&abriv_location_id); err != nil {
			tx.Rollback()
			return err
		}

		if _, err := prepared.Exec(row, course_title_id, instructor_id, department_id, location_id, abriv_location_id); err != nil {
			tx.Rollback()
			return err
		}
	}

	if err := tx.Commit(); err != nil {
		return err
	}

	return nil
}

func (v *VectorDB) buildFromCSV(csv_path string) error {
	building_map := map[string]string{
		"ONL": "Online",
		"TBA": "To Be Assigned",
		"CO":  "Cowell Hall",
		"LS":  "Lo Schiavo",
		"FR":  "Fromm Hall",
		"GL":  "Gleeson Library",
		"HR":  "Harney Science Center",
		"KA":  "Kalmanovitz Hall",
		"MH":  "Malloy Hall",
		"LM":  "Lone Mountain Main",
		"LME": "Lone Mountain East",
		"ST":  "Studio Theater",
		"KN":  "Kendrick Hall",
		"ZL":  "Dorraine Zief Law Library",
		"KO":  "Koret Health and Recreation Center",
		"ED":  "School of Education",
		"MA":  "281 Masonic",
	}

	// Make temporary data structures
	course_titles := make(map[string]struct{})
	instructors := make(map[string]struct{})
	departments := make(map[string]struct{})
	locations := make(map[string]struct{})
	abriv_locations := make(map[string]struct{})
	csv_rows := make(map[string]struct {
		course_title   string
		instructor     string
		department     string
		location       string
		abriv_location string
	})

	// Open CSV
	f, err := os.Open(csv_path)
	if err != nil {
		return err
	}
	defer f.Close()

	// Read header and build header map
	r := csv.NewReader(f)
	header, err := r.Read()
	if err != nil {
		return err
	}
	header_idx := make(map[string]int)
	for i, collumn_title := range header {
		header_idx[strings.TrimSpace(collumn_title)] = i
	}

	// Create info extractor
	getInfo := func(collumn_title string, row []string) string {
		if i, ok := header_idx[collumn_title]; ok && i < len(row) {
			return strings.TrimSpace(row[i])
		}
		return ""
	}

	// Extract all course info
	for {
		// Read row
		row, err := r.Read()
		if err != nil {
			if err == io.EOF {
				break
			}
			return err
		}

		// Record queryable info
		course_title := getInfo("SUBJ", row) + getInfo("CRSE NUM", row) + " | " +
			getInfo("Title Short Desc", row)
		instructor_first := getInfo("Primary Instructor First Name", row)
		instructor_last := getInfo("Primary Instructor Last Name", row)
		department := getInfo("SUBJ", row)
		abriv_location := getInfo("BLDG", row)

		// Concatenate instructor name
		instructor := strings.TrimSpace(instructor_first + " " + instructor_last)
		if instructor == "" {
			instructor = "TBA"
		}

		// Clean location names
		location := ""
		if full_name, ok := building_map[abriv_location]; ok {
			location = full_name
		} else if abriv_location != "" {
			location = abriv_location
		} else {
			abriv_location = "TBA"
			location = "TBA"
		}

		// Clean location in csv row
		var csv_text strings.Builder
		for i, collumn := range row {
			if i != header_idx["BLDG"] {
				csv_text.WriteString(collumn)
			} else {
				csv_text.WriteString(location)
				csv_text.WriteString(fmt.Sprintf("(%s)", abriv_location))
			}
			csv_text.WriteString(",")
		}

		// Populate maps and slice
		course_titles[course_title] = struct{}{}
		instructors[instructor] = struct{}{}
		departments[department] = struct{}{}
		locations[location] = struct{}{}
		abriv_locations[abriv_location] = struct{}{}
		csv_rows[csv_text.String()] = struct {
			course_title   string
			instructor     string
			department     string
			location       string
			abriv_location string
		}{
			course_title,
			instructor,
			department,
			location,
			abriv_location,
		}
	}

	// Insert gathered items into the database
	if err := v.addItems("course_titles", course_titles); err != nil {
		return err
	}
	if err := v.addItems("instructors", instructors); err != nil {
		return err
	}
	if err := v.addItems("departments", departments); err != nil {
		return err
	}
	if err := v.addItems("locations", locations); err != nil {
		return err
	}
	if err := v.addItems("abriv_locations", abriv_locations); err != nil {
		return err
	}
	if err := v.addCSVRows(csv_rows); err != nil {
		return err
	}

	return nil
}
