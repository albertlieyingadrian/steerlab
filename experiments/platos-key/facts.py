"""Build the candidate fact set: (relation, template, subject, answer).

Sources:
- `data/lre_factual/`: the factual relations of "Linearity of Relation Decoding in Transformer Language Models"
  (github.com/evandez/relations, MIT licence). Relations with fewer than 10 distinct answers are dropped, so a
  confused model cannot hit the donor's answer by chance.
- Hand-written lists below (world capitals, U.S. state capitals, book authors, film directors, chemical symbols,
  painters). A wrong label here only removes the fact: every analysis keeps only facts the models recall themselves.

Writes data/facts.jsonl, one candidate per line.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent

# LRE relation -> template we use (zero-shot, ends right before the answer).
LRE = {
    "city_in_country": "{} is a city in the country of",
    "company_hq": "{} is headquartered in the city of",
    "country_capital_city": "The capital city of {} is",
    "country_currency": "The official currency of {} is the",
    "country_language": "People in {} speak",
    "country_largest_city": "The largest city in {} is",
    "food_from_country": "{} originates from the country of",
    "landmark_in_country": "{} is in the country of",
    "person_native_language": "The native language of {} is",
    "person_occupation": "{} works as a",
    "product_by_company": "{} was created by the company",
    "star_constellation": "{} is part of the constellation named",
    "superhero_person": "The secret identity of {} is",
    "superhero_archnemesis": "The archnemesis of {} is",
    "company_ceo": "The CEO of {} is",
    "person_university": "For university, {} attended",
    "pokemon_evolutions": "{} evolves into",
    "person_band_lead_singer": "{} is the lead singer of",
}

CAPITALS = """Afghanistan:Kabul;Albania:Tirana;Algeria:Algiers;Argentina:Buenos Aires;Armenia:Yerevan;Australia:Canberra;
Austria:Vienna;Azerbaijan:Baku;Bangladesh:Dhaka;Belarus:Minsk;Belgium:Brussels;Bolivia:Sucre;Brazil:Brasília;
Bulgaria:Sofia;Cambodia:Phnom Penh;Cameroon:Yaoundé;Canada:Ottawa;Chile:Santiago;China:Beijing;Colombia:Bogotá;
Costa Rica:San José;Croatia:Zagreb;Cuba:Havana;Cyprus:Nicosia;Denmark:Copenhagen;Ecuador:Quito;Egypt:Cairo;
Estonia:Tallinn;Ethiopia:Addis Ababa;Finland:Helsinki;France:Paris;Georgia:Tbilisi;Germany:Berlin;Ghana:Accra;
Greece:Athens;Guatemala:Guatemala City;Hungary:Budapest;Iceland:Reykjavik;India:New Delhi;Indonesia:Jakarta;
Iran:Tehran;Iraq:Baghdad;Ireland:Dublin;Israel:Jerusalem;Italy:Rome;Jamaica:Kingston;Japan:Tokyo;Jordan:Amman;
Kazakhstan:Astana;Kenya:Nairobi;Kuwait:Kuwait City;Laos:Vientiane;Latvia:Riga;Lebanon:Beirut;Libya:Tripoli;
Lithuania:Vilnius;Luxembourg:Luxembourg;Madagascar:Antananarivo;Malaysia:Kuala Lumpur;Mali:Bamako;Malta:Valletta;
Mexico:Mexico City;Mongolia:Ulaanbaatar;Morocco:Rabat;Mozambique:Maputo;Myanmar:Naypyidaw;Nepal:Kathmandu;
Netherlands:Amsterdam;New Zealand:Wellington;Nicaragua:Managua;Nigeria:Abuja;North Korea:Pyongyang;Norway:Oslo;
Oman:Muscat;Pakistan:Islamabad;Panama:Panama City;Paraguay:Asunción;Peru:Lima;Philippines:Manila;Poland:Warsaw;
Portugal:Lisbon;Qatar:Doha;Romania:Bucharest;Russia:Moscow;Rwanda:Kigali;Saudi Arabia:Riyadh;Senegal:Dakar;
Serbia:Belgrade;Singapore:Singapore;Slovakia:Bratislava;Slovenia:Ljubljana;Somalia:Mogadishu;South Africa:Pretoria;
South Korea:Seoul;Spain:Madrid;Sri Lanka:Colombo;Sudan:Khartoum;Sweden:Stockholm;Switzerland:Bern;Syria:Damascus;
Taiwan:Taipei;Tanzania:Dodoma;Thailand:Bangkok;Tunisia:Tunis;Turkey:Ankara;Uganda:Kampala;Ukraine:Kyiv;
United Arab Emirates:Abu Dhabi;United Kingdom:London;United States:Washington;Uruguay:Montevideo;
Uzbekistan:Tashkent;Venezuela:Caracas;Vietnam:Hanoi;Yemen:Sanaa;Zambia:Lusaka;Zimbabwe:Harare;Haiti:Port-au-Prince;
Honduras:Tegucigalpa;El Salvador:San Salvador;Dominican Republic:Santo Domingo;Bahrain:Manama;Bhutan:Thimphu;
Botswana:Gaborone;Namibia:Windhoek;Angola:Luanda;Sierra Leone:Freetown;Liberia:Monrovia;Moldova:Chișinău;
Bosnia and Herzegovina:Sarajevo;North Macedonia:Skopje;Montenegro:Podgorica;Kyrgyzstan:Bishkek;Tajikistan:Dushanbe;
Turkmenistan:Ashgabat;Papua New Guinea:Port Moresby;Fiji:Suva;Czech Republic:Prague"""

STATE_CAPITALS = """Alabama:Montgomery;Alaska:Juneau;Arizona:Phoenix;Arkansas:Little Rock;California:Sacramento;
Colorado:Denver;Connecticut:Hartford;Delaware:Dover;Florida:Tallahassee;Georgia:Atlanta;Hawaii:Honolulu;Idaho:Boise;
Illinois:Springfield;Indiana:Indianapolis;Iowa:Des Moines;Kansas:Topeka;Kentucky:Frankfort;Louisiana:Baton Rouge;
Maine:Augusta;Maryland:Annapolis;Massachusetts:Boston;Michigan:Lansing;Minnesota:Saint Paul;Mississippi:Jackson;
Missouri:Jefferson City;Montana:Helena;Nebraska:Lincoln;Nevada:Carson City;New Hampshire:Concord;New Jersey:Trenton;
New Mexico:Santa Fe;New York:Albany;North Carolina:Raleigh;North Dakota:Bismarck;Ohio:Columbus;Oklahoma:Oklahoma City;
Oregon:Salem;Pennsylvania:Harrisburg;Rhode Island:Providence;South Carolina:Columbia;South Dakota:Pierre;
Tennessee:Nashville;Texas:Austin;Utah:Salt Lake City;Vermont:Montpelier;Virginia:Richmond;Washington:Olympia;
West Virginia:Charleston;Wisconsin:Madison;Wyoming:Cheyenne"""

BOOKS = """Pride and Prejudice:Jane Austen;Emma:Jane Austen;1984:George Orwell;Animal Farm:George Orwell;
The Great Gatsby:F. Scott Fitzgerald;Moby-Dick:Herman Melville;War and Peace:Leo Tolstoy;Anna Karenina:Leo Tolstoy;
Crime and Punishment:Fyodor Dostoevsky;The Brothers Karamazov:Fyodor Dostoevsky;Hamlet:William Shakespeare;
Macbeth:William Shakespeare;Romeo and Juliet:William Shakespeare;Othello:William Shakespeare;King Lear:William Shakespeare;
Don Quixote:Miguel de Cervantes;Ulysses:James Joyce;Dubliners:James Joyce;The Odyssey:Homer;The Iliad:Homer;
Frankenstein:Mary Shelley;Dracula:Bram Stoker;Jane Eyre:Charlotte Brontë;Wuthering Heights:Emily Brontë;
Oliver Twist:Charles Dickens;Great Expectations:Charles Dickens;A Tale of Two Cities:Charles Dickens;
David Copperfield:Charles Dickens;Les Misérables:Victor Hugo;The Hunchback of Notre-Dame:Victor Hugo;
The Catcher in the Rye:J. D. Salinger;To Kill a Mockingbird:Harper Lee;Brave New World:Aldous Huxley;
The Old Man and the Sea:Ernest Hemingway;A Farewell to Arms:Ernest Hemingway;The Grapes of Wrath:John Steinbeck;
Of Mice and Men:John Steinbeck;East of Eden:John Steinbeck;Lolita:Vladimir Nabokov;The Hobbit:J. R. R. Tolkien;
The Lord of the Rings:J. R. R. Tolkien;Harry Potter and the Philosopher's Stone:J. K. Rowling;
The Adventures of Tom Sawyer:Mark Twain;Adventures of Huckleberry Finn:Mark Twain;Madame Bovary:Gustave Flaubert;
The Divine Comedy:Dante Alighieri;One Hundred Years of Solitude:Gabriel García Márquez;
Love in the Time of Cholera:Gabriel García Márquez;The Metamorphosis:Franz Kafka;The Trial:Franz Kafka;
Fahrenheit 451:Ray Bradbury;Slaughterhouse-Five:Kurt Vonnegut;Catch-22:Joseph Heller;Beloved:Toni Morrison;
The Picture of Dorian Gray:Oscar Wilde;Heart of Darkness:Joseph Conrad;Gulliver's Travels:Jonathan Swift;
Robinson Crusoe:Daniel Defoe;Treasure Island:Robert Louis Stevenson;The Time Machine:H. G. Wells;
The War of the Worlds:H. G. Wells;Alice's Adventures in Wonderland:Lewis Carroll;The Da Vinci Code:Dan Brown;
The Shining:Stephen King;Carrie:Stephen King;It:Stephen King;Atlas Shrugged:Ayn Rand;The Fountainhead:Ayn Rand;
On the Origin of Species:Charles Darwin;The Communist Manifesto:Karl Marx;Das Kapital:Karl Marx;
The Republic:Plato;The Prince:Niccolò Machiavelli;Leviathan:Thomas Hobbes;The Wealth of Nations:Adam Smith;
A Brief History of Time:Stephen Hawking;Faust:Johann Wolfgang von Goethe;
The Little Prince:Antoine de Saint-Exupéry;The Stranger:Albert Camus;The Plague:Albert Camus;
Things Fall Apart:Chinua Achebe;Lord of the Flies:William Golding;Dune:Frank Herbert;Foundation:Isaac Asimov;
I, Robot:Isaac Asimov;Neuromancer:William Gibson;The Handmaid's Tale:Margaret Atwood;Little Women:Louisa May Alcott;
Uncle Tom's Cabin:Harriet Beecher Stowe;The Scarlet Letter:Nathaniel Hawthorne;Walden:Henry David Thoreau;
Leaves of Grass:Walt Whitman;The Raven:Edgar Allan Poe;Paradise Lost:John Milton;The Canterbury Tales:Geoffrey Chaucer;
Siddhartha:Hermann Hesse;Steppenwolf:Hermann Hesse;The Road:Cormac McCarthy;Gone with the Wind:Margaret Mitchell;
The Sun Also Rises:Ernest Hemingway;Mrs Dalloway:Virginia Woolf;To the Lighthouse:Virginia Woolf;
Middlemarch:George Eliot;Vanity Fair:William Makepeace Thackeray;The Count of Monte Cristo:Alexandre Dumas;
The Three Musketeers:Alexandre Dumas;Twenty Thousand Leagues Under the Seas:Jules Verne;
Around the World in Eighty Days:Jules Verne;Charlie and the Chocolate Factory:Roald Dahl;Matilda:Roald Dahl;
The Chronicles of Narnia:C. S. Lewis;A Game of Thrones:George R. R. Martin;The Hunger Games:Suzanne Collins;
Twilight:Stephenie Meyer;The Alchemist:Paulo Coelho;Doctor Zhivago:Boris Pasternak;Invisible Man:Ralph Ellison"""

FILMS = """Interstellar:Christopher Nolan;Inception:Christopher Nolan;The Dark Knight:Christopher Nolan;Memento:Christopher Nolan;
Oppenheimer:Christopher Nolan;Jaws:Steven Spielberg;E.T. the Extra-Terrestrial:Steven Spielberg;Jurassic Park:Steven Spielberg;
Schindler's List:Steven Spielberg;Saving Private Ryan:Steven Spielberg;Pulp Fiction:Quentin Tarantino;
Kill Bill:Quentin Tarantino;Reservoir Dogs:Quentin Tarantino;Django Unchained:Quentin Tarantino;
The Godfather:Francis Ford Coppola;Apocalypse Now:Francis Ford Coppola;Taxi Driver:Martin Scorsese;
Goodfellas:Martin Scorsese;The Departed:Martin Scorsese;Raging Bull:Martin Scorsese;Psycho:Alfred Hitchcock;
Vertigo:Alfred Hitchcock;Rear Window:Alfred Hitchcock;The Birds:Alfred Hitchcock;2001: A Space Odyssey:Stanley Kubrick;
A Clockwork Orange:Stanley Kubrick;Full Metal Jacket:Stanley Kubrick;Dr. Strangelove:Stanley Kubrick;
Titanic:James Cameron;Avatar:James Cameron;The Terminator:James Cameron;Aliens:James Cameron;Alien:Ridley Scott;
Blade Runner:Ridley Scott;Gladiator:Ridley Scott;Star Wars:George Lucas;Fight Club:David Fincher;Se7en:David Fincher;
The Social Network:David Fincher;Gone Girl:David Fincher;Forrest Gump:Robert Zemeckis;
Back to the Future:Robert Zemeckis;Spirited Away:Hayao Miyazaki;My Neighbor Totoro:Hayao Miyazaki;
Princess Mononoke:Hayao Miyazaki;Seven Samurai:Akira Kurosawa;Rashomon:Akira Kurosawa;Parasite:Bong Joon-ho;
Snowpiercer:Bong Joon-ho;Citizen Kane:Orson Welles;Casablanca:Michael Curtiz;Annie Hall:Woody Allen;Manhattan:Woody Allen;
The Grand Budapest Hotel:Wes Anderson;Moonrise Kingdom:Wes Anderson;Pan's Labyrinth:Guillermo del Toro;
The Shape of Water:Guillermo del Toro;Black Panther:Ryan Coogler;Get Out:Jordan Peele;La La Land:Damien Chazelle;
Whiplash:Damien Chazelle;Lost in Translation:Sofia Coppola;Mulholland Drive:David Lynch;Blue Velvet:David Lynch;
Eraserhead:David Lynch;The Revenant:Alejandro González Iñárritu;Birdman:Alejandro González Iñárritu;
Gravity:Alfonso Cuarón;Roma:Alfonso Cuarón;Arrival:Denis Villeneuve;Blade Runner 2049:Denis Villeneuve;
Mad Max: Fury Road:George Miller;The Silence of the Lambs:Jonathan Demme;Platoon:Oliver Stone;Scarface:Brian De Palma;
Rocky:John G. Avildsen;The Exorcist:William Friedkin;Halloween:John Carpenter;The Thing:John Carpenter;
Lawrence of Arabia:David Lean;La Dolce Vita:Federico Fellini;Amélie:Jean-Pierre Jeunet;Braveheart:Mel Gibson;
Toy Story:John Lasseter;Up:Pete Docter;Inside Out:Pete Docter;Ratatouille:Brad Bird;The Incredibles:Brad Bird;
Barbie:Greta Gerwig;Lady Bird:Greta Gerwig;The Truman Show:Peter Weir;Slumdog Millionaire:Danny Boyle;
Trainspotting:Danny Boyle;Edward Scissorhands:Tim Burton;Beetlejuice:Tim Burton"""

ELEMENTS = """hydrogen:H;helium:He;lithium:Li;carbon:C;nitrogen:N;oxygen:O;fluorine:F;neon:Ne;sodium:Na;magnesium:Mg;
aluminium:Al;silicon:Si;phosphorus:P;sulfur:S;chlorine:Cl;argon:Ar;potassium:K;calcium:Ca;titanium:Ti;chromium:Cr;
manganese:Mn;iron:Fe;cobalt:Co;nickel:Ni;copper:Cu;zinc:Zn;arsenic:As;bromine:Br;krypton:Kr;silver:Ag;tin:Sn;
iodine:I;xenon:Xe;platinum:Pt;gold:Au;mercury:Hg;lead:Pb;uranium:U;plutonium:Pu;radon:Rn;tungsten:W;antimony:Sb;
barium:Ba;cesium:Cs;strontium:Sr;radium:Ra;boron:B;beryllium:Be;selenium:Se;bismuth:Bi"""

PAINTINGS = """the Mona Lisa:Leonardo da Vinci;The Last Supper:Leonardo da Vinci;The Starry Night:Vincent van Gogh;
Sunflowers:Vincent van Gogh;The Scream:Edvard Munch;Guernica:Pablo Picasso;Les Demoiselles d'Avignon:Pablo Picasso;
The Persistence of Memory:Salvador Dalí;The Birth of Venus:Sandro Botticelli;Girl with a Pearl Earring:Johannes Vermeer;
The Night Watch:Rembrandt;The Kiss:Gustav Klimt;American Gothic:Grant Wood;Water Lilies:Claude Monet;
Impression, Sunrise:Claude Monet;The Creation of Adam:Michelangelo;The School of Athens:Raphael;
The Garden of Earthly Delights:Hieronymus Bosch;Las Meninas:Diego Velázquez;The Third of May 1808:Francisco Goya;
Liberty Leading the People:Eugène Delacroix;The Great Wave off Kanagawa:Hokusai;Nighthawks:Edward Hopper;
The Son of Man:René Magritte;Campbell's Soup Cans:Andy Warhol;The Arnolfini Portrait:Jan van Eyck;
A Sunday Afternoon on the Island of La Grande Jatte:Georges Seurat;Whistler's Mother:James McNeill Whistler;
The Hay Wain:John Constable;Composition with Red, Blue and Yellow:Piet Mondrian"""

HAND = {
    "world_capital": ("The capital of {} is", CAPITALS),
    "us_state_capital": ("The capital of the U.S. state of {} is", STATE_CAPITALS),
    "book_author": ("The book {} was written by", BOOKS),
    "film_director": ("The film {} was directed by", FILMS),
    "element_symbol": ("The chemical symbol for {} is", ELEMENTS),
    "painting_artist": ("{} was painted by", PAINTINGS),
}


def parse(block):
    out = []
    for item in block.replace("\n", "").split(";"):
        if not item.strip():
            continue
        subj, ans = item.rsplit(":", 1)
        out.append((subj.strip(), ans.strip()))
    return out


def build():
    rows, seen = [], set()
    for rel, tmpl in LRE.items():
        d = json.loads((HERE / "data/lre_factual" / f"{rel}.json").read_text())
        for s in d["samples"]:
            key = (rel, s["subject"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {"relation": rel, "template": tmpl, "subject": s["subject"], "answer": s["object"], "source": "lre"}
            )
    for rel, (tmpl, block) in HAND.items():
        for subj, ans in parse(block):
            key = (rel, subj)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"relation": rel, "template": tmpl, "subject": subj, "answer": ans, "source": "hand"})
    for i, r in enumerate(rows):
        r["id"] = i
    out = HERE / "data/facts.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    by = {}
    for r in rows:
        by[r["relation"]] = by.get(r["relation"], 0) + 1
    print(len(rows), "candidate facts;", by)


if __name__ == "__main__":
    build()
