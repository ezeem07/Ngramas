import spacy
import string
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

nlp = spacy.load("es_core_news_sm")

LINEAS = [
    "La educación que sueño para el 2025 es una educación donde volvamos una mirada hacia nuestro campo hacia nuestras raíces a la esencia de lo que somos donde valoremos a nuestros campesinos y poder interactuar con ellos. También que no olvidemos la cátedra donde nos enseñaban a respetar a nuestro mayores, símbolos patrios, valores etc. y por ultimo no dejemos que se pierda la enseñanza de las manualidades como una forma de esparcimiento y aprendizaje alterno, ese seria mi sueño de volver a retomar cosas que ya se han perdido en nuestra educación actual, con esto no quiero decir que vamos a retroceder si no rescatar cosas que son importantes en nuestra vida.",
    "La educación que yo sueño para COLOMBIA para el año 2025 la describiré de la siguiente manera: Que se oriente sobre una catedra en conciencia política que involucre la construcción y toma de decisiones donde la ciudadanía participe con las garantías correspondientes para visibilizar completamente un estado de derecho con todas las garantías que esto conlleva según la Constitución Política de Colombia. Que nuestras instituciones puedan inculcar en la ciudadanía que quiere acceder a una formación académica construyendo desde los planes institucionales de educación, estos elementos fortalecidos desde todos los organismos institucionales descentralizados y centralizado: espíritu desde un conocimiento de la cosmovisión del mundo, universo y realidad nacional desde los diferentes contextos que la conforman; mente donde se de apertura a los diferentes conocimientos garantizando la investigación, innovación donde técnica y tecnología como recursos a utilizarse una infraestructura de calidad que posibilite su utilización cuando sea requerido por los docentes y los estudiantes en formación académica y cuerpo con la enseñanza o practica de diferentes deportes o las diferentes expresiones del artes con personal especializado en estas áreas que permitan se puedan descubrir, potenciar aptitudes y habilidades en las personas que lo practiquen para que tengan una real opción de éxito para su vida personal y profesional. Todo esto apuntando a una realidad globalizada desde una mirada nacional. Cabe resaltar que si se quiere una educación de calidad que apunte a una sociedad con condiciones de equidad e igualdad, se debe mejorar totalmente la infraestructura de todas las instituciones públicas de educación, teniendo en cuenta el contexto donde están inmersas la población que puede acceder a la misma, el potencial social, político y económico, que se puede desarrollar en las mismas.",
    "Sueño con una educación de calidad, inclusiva, con equidad y llena de oportunidades para todos los que deseen estudiar desde su primera infancia hasta su universidad, una educación gratuita y participativa, sin vacíos, una educación que preste el servicio educativo con excelencia, que sea una educacion propia teniendo en cuenta nuestras costumbres y características demográficas, con infraestructura acorde a nuestras regiones, ambientalista, cómoda y segura, con dotación de elementos pedagógicos que permitan un mejor aprendizaje, una educación bilingue e intercultural, que nos permita relacionarnos y comunicarnos con todos, una educación que ya no sea mediocre, y sea un cumplimiento de ley, que sea una educación de paz consciente de que el futuro de un país esta en tener una comunidad educada autosostenible y con sentido de pertenencia. Se necesita que los educadores que comparten sus saberes y conocimientos sean educadores con sentido de pertenencia, con excelentes conocimientos y pedagogos, que no sean un cupo mas por llenar. La educación que sueño es una educación que nos permita salir de la pobreza, la violencia y la corrupción que tristemente no le ha permitido a Colombia salir adelante.",
    "Educación superior gratuita para todos, que el gobierno nacional a través de las universidades publicas tenga la bondad de brindar mayores cupos de acceso a las mismas.",
    "Contar con una educación de calidad, equitativa que reconozca la diversidad del país, que atienda las necesidades regionales y no solo este orientada la productividad económica, que sea una educación que forme en valores, respeto por las diferencias, que forme personas con ética.",
    "Una educación financiada en un sistema general de aportes destinados a un fondo nacional para la educación, que garantiza a cada colombiano una educación de calidad y que le permita estudiar sus niveles básico, media y una carrera de su elección bien sea en los niveles técnico profesional, tecnólogo o profesional. Dicho sistema tomará sus aportes de un 1% sobre todo contrato laboral, contrato por prestación de servicios, mesadas pensionales y conexos.",
    "La educación que sueño al 2025 es una educación de calidad, incluyente y participativa. Es una educación que ayude de manera real al crecimiento y desarrollo del país.",
    "La educación debe estar mas orientada a desarrollar conocimientos en el agro, medio ambiente y tecnologías de la información, puesto que con esto podremos sacar provecho de los recursos naturales con los que cuenta Colombia.",
    "Sueño con que la educación llegue a todos los rincones de mi País, que todos los niños, sin distinción de clases puedan tener acceso desde temprana edad a una educación sólida y de calidad, así como a un plan de nutrición dentro de las escuelas que les permita recibir su educación sin hambre. Sueño con profesores capacitados para impartir conocimientos a los jóvenes futuro de nuestra nación y que estos maestros ganen un salario acorde a la responsabilidad que tienen en sus manos, que es la construcción de el futuro desarrollo económico de Colombia. Es necesario que los gobiernos inviertan en convenios internacionales para que los maestros aprendan de las experiencias exitosas de educación en otros Países como Alemania o Finlandia.",
    "Definitivamente la educación es el único camino y mas ahora que se suscribió el acuerdo de paz, se han hecho esfuerzos importantes pero estamos muy lejos. Propongo: Eliminación de todos esos subsidios que a lo único que contribuyen es a cultivar mas miseria y pobreza. Esos recursos destinarlos a acondicionar las instituciones educativas, para jornadas únicas tal como se vive a nivel mundial, de tal manera que la familia pueda dejar su hijo con la certeza que la escuela brindara todo en condiciones dignas, alimentación, refrigerio, textos, ayudas educativas, transporte, podemos transformar familias si hay mayor permanencia en la escuela pero en condiciones dignas para todos. Planes de retiro voluntario, para que las personas vinculadas a la educación que no se sientan en condiciones de afrontar los nuevos retos puedan dejar libres los espacios que ocupan y esos se llenen con nuevos profesionales de la docencia. Fortalecer la colaboración Interinstitucional para lograr hacer equipos efectivos de protección a niños jóvenes y adolescentes que haga efectivo su derecho a la educación integral. Hacer posible una educación inclusiva, con los apoyos en recurso humano, cualificación del recurso existente, tecnológicos.",
    "Mejor calidad, mejores profesores que permitan a los niños pensar y analizar las situación del mundo, su país, su comunidad, su familia, su historia. Acceso universal desde la primera infancia.",
    "Sueño una educación que posibilite abrir espacios para el encuentro pedagógico y didáctico, que posibilita aprender de oído, visibilizando las voces y lenguajes y además reconocer al otro y lo otro, para así generar acciones formativas hacia la comprensión de la condición humana, para lograr identificar las realidad de los sujetos, generando escenarios para el aprendizaje, la enseñanza y la construcción colectiva de la gestión escolar.",
    "Sueño con una educación digna en igualdad de condiciones y oportunidades con niños y jóvenes interesados en aprender y con un acompañamiento dinámico, docentes inquietos e interesados en romper con lo tradicional y convertir el arte de enseñar en la mejor herramienta transformadora de la nuevas generaciones.",
    "Una educación pertinente que me habilite a un trabajo digno que me permita sostener mi familia y alcanzar mis aspiraciones. Una educación sensible, que alimente el alma, que elimine todos los prejuicios, que nos enseñe que con la compasión se adelanta, que con el perdón se crece, y que la unión nos fortalece.",
    "Una educación que desarrolle las capacidades individuales, que los niños piensen, desarrollen, que la medición no sea una calificación.",
    "Docentes mejor pagados, es decir mejor salario. Con oportunidades y obligaciones de seguir estudiando. Que solo sean licenciados quienes ejerzan la profesión, no cualquier profesional sino agentes con vocación que estudien para ello y que tracen una verdadera linea para la educación del país. Necesitamos renovar los profesores. Un computador por profesor o tabletas donde cada uno haga y presente su clase. No más profesores con miedo a las TIC.",
    "Una educacion en valores con el apoyo de la familia, con mirada pluralista integral e integradora que desarrolle el pensamiento y accionar científico, social y etico que fomente la identidad y pertinencia con su entorno, en busca de alternativas de solución a las dificultades, circunstancias y propuestas para mejorar la calidad de vida local regional y nacionalmente.",
    "Una educación que se construya desde la identidades particulares de las regiones de Colombia, promueva las actitudes y aptitudes sobre las competencias como soportes del aprendizaje y liderazgo y, sensibilice sobre el respeto y la valoración por el otro como parte de un proyecto tanto individual como común de vida y Nación.",
    "Yo sueño con una educación centrada en las necesidades de cada individuo. Que lo prepare tanto en los distintos conocimientos o áreas que se requieren en cada edad o sistema educativo, que no descuide la parte espiritual y creativa del ser. Que se invierta mucho en la educación, capacitando a los docentes en diferentes áreas y técnicas nuevas para ser del conocimiento una lúdica atractiva sin dejarle todo el papel a la tecnología. Retomar algunas estrategias verticalistas que fueron de gran apoyo para el conocimiento de nuestros padres y abuelos como era la utilización de la memoria, la exigencia en las escrituras significativas, el análisis de textos en la representación de centros literarios. No dejar todo a lo virtual. Retomar la metodología de conversatorios y cuenteros. Retomar la cátedra de urbanidad respeto por el otro.",
    "Una educación en donde todos los niños alcancen las competencias básicas en educación.",
    "Una educación con estrecha conexión al ámbito empresarial y cultural de las comunidades de aprendizaje. Un espacio formativo basado en el pensamiento creativo y en el desarrollo de bienestar social. Una educación de oportunidades. Un educación con profesores reconocidos.",
    "Una educación que no copie los modelos internacionales sino que sea desarrollada y adaptada a las necesidades Colombianas y a las necesidades regionales y municipales dentro de Colombia.",
    "Sueño con una educación inclusiva, pero completamente enfocada para el desarrollo personal y social, donde los progresos sirvan para construir proyectos de vida, más que para memorizar fechas. Donde la historia sea una narración no estática y donde las matemáticas se vean en la ciencia práctica. Sueño con que un bachiller sepa administrar sus finanzas, que conozca cómo funcionan las instituciones públicas de control, el gobierno y el congreso, que sepa organizar un cronograma de trabajo y una hoja de vida, que viva experiencias sociales de voluntariado antes de escoger una profesión u oficio, que utilice diversas herramientas y formatos para construir propuestas de emprendimiento o de mejoría de las empresas. Que cada colombiano y colombiana que se formen comprendan nuestro territorio y sus oportunidades en un escenario de postconflicto.",
    "Que llegue a los puntos mas remotos del país.",
    "Me sueño con una educación en la que las familias regresen a las escuelas, se nutra la academia como el principal eje de la escuela y que los maestros seamos esos agentes que acompañamos el proceso de enseñanza aprendizaje de los estudiantes, los que motivados por indagar sobre el mundo y lo que en el ocurre se interesan por conocerlo y transformarlo y para ello requieren de la compañía de familias preparadas y maestros mucho más preparados que sean ejemplo.",
    "La educación que sueño para las futuras generaciones, debe cumplir con ciertas características. Sueño con una educación donde la calidad sea prioridad, no la cantidad. En la actualidad creen que es suficiente con que los niños estén en una institución educativa, eso no es suficiente, muchos van allí a perder el tiempo, o quieren superarse pero los recursos de su institución lo impiden, además obligarlos dificulta las cosas. Pienso que las instituciones educativas, deben someterse a revisiones periódicas, y constantes análisis, para medir su calidad. Estos procesos deben ser rigurosos, ya que el presupuesto siempre lo desvían, sobornan a los auditores, y la institución no invierte en el material necesario para sus alumnos; deben corroborar que se cumplan los requisitos, por ejemplo, que funcionen los órganos rectores, que la biblioteca sea utilizada y anualmente el material educativo sea actualizado, y el personal docente, capacitado, sin olvidarse de las mejoras en la planta física de la institución.",
    "La educación es el arma mas poderosa para el pueblo, considero que debe haber una educación de calidad, con cualificación docente, esto implica invertir mas en educación, salarios docentes, bibliotecas, materiales, salidas. Dejar de la lado lo público como lo malo y lo privado como lo mejor, y apuntarle a una educación para el progreso social, es necesario mas universidades públicas, y mas oportunidades de empleo.",
    "Colombia debe de tener en el aula de clase una pedagogía más constructivista dejando de lado tanto conductismo. Enseñando a los niños a aprender de forma más colaborativa pensando en los otros.",
    "Sueño con un modelo educativo dinámico, vigente, pertinente y visionario, donde los estudiantes sean potenciados en sus habilidades innatas, donde los docentes descubran talentos y donde los padres de familia aporten en la construcción de una sociedad con valores y dispuesta a salir adelante.",
    "La educación que sueño para el 2025, es una educación más comprometida con el pueblo, más equitativa, participativa, que proponga, pero que también rete, que de oportunidades a todos. Una educación que tenga en cuenta el contexto, las necesidades particulares, donde la corrupción sea excluida de todos sus ámbitos para que realmente lleguen los recursos donde deben llegar a cada una de las comunidades del país y no se queden en los bolsillos de unos pocos que viven amasando dinero pensando sólo en ellos, para ello debe crear una política de educación regulada pero donde sea la mismas comunidades que se encarguen de fiscalizar y regular los recursos. Además es importante visibilizar de una manera diferente la Educación en Colombia, ya que la Cantidad está estrechamente ligada si se quiere alcanzar la Calidad, pues si vemos países como Finlandia, Canadá, entre otros el número de estudiantes por docentes no sobrepasa de los 20 y aún menos, pero en Colombia tenemos hacinamiento de 45 a 50 estudiantes por docente. Con mayor inversión en el campo, con Mega-colegios en las veredas, equipados completamente, laboratorios y salas de lectura, donde se fomente la investigación, la ciencia. Con docentes idóneos con vocación y amor por su labor.",
    "Sueño una educación donde los gobiernos destinen los recursos realmente a los estudiantes, infraestructura, material didáctico, alimentación y todo lo que se requiera para el proceso de enseñanza aprendizaje. Una educación donde los padres se vinculen realmente al proceso con y por sus hijos.",
    "Educación en igualdad de condiciones y oportunidades, con escenarios que permitan desarrollar competencias ciudadanas, básicas y laborales. Con un currículo unificado que a través de los ejes transversales construya el ciudadano integral que el país requiere, en un ambiente en el que las Tic predominan como método de aprendizaje.",
    "Sueño con una educación al alcance de todos; donde también los espacios de la educación informalidad sean concebidos como lugares de conocimiento valido y no simples saberes. Que en este camino que se ha emprendido para la paz sea la educación el pilar transformador del país, esto quiere decir entre otras cosas que el Estado debe comprometer el dinero destinado a la guerra en mayor inversión al sector educativo, pero no con becas en un sistema depredador como lo es el ICETEX, o multitud de cupos en educación técnica, porque si bien es cierto que la nación necesita de mano de obra cualificada, también necesita el impulso y apoyo a los investigadores, científicos, artistas, profesores, en fin personas que generen un nuevo país, que haga su propia marcha, con una nueva mentalidad creadora y no servil.",
    "Me sueño unas aulas de clase llenas de color, donde los jovenes puedan hablar, participar, jugar, cantar, pero sobre todo reir. Soy licenciada en lengua castellana y creo firmemente en una educación donde se promueva no solo los contenidos y conocimientos de un currículo, sino que se trabaje desde ser, desde lo que viven los jovenes, desde lo que son y lo que quieren ser. La educacion debe apostarle al hacer del aula un espacio de encuentro entre lo que es cada joven, lo que sabe, lo que siente y lo que quiere aprender y ser el docente ese mediador que lo guía y lo acompaña.",
    "Que la calidad de los colegios públicos sea igual o mejor que los privados para que todos puedan tener acceso a la educación superior.",
    "Sueño con una educación donde desde temprana edad se maneje la interdisciplinariedad, es decir que las ciencias básicas y sociales que se dicten estén relacionadas una con la otra, esto acompañado de espacios de prácticas de campo donde se aplique lo aprendido disponiendo de la ayuda de los docentes, ademas que se mantengan distanciados los roles que deben tener los padres y los educadores, es decir que el educador cumpla con su rol de educador y los padres con su rol de padres.",
]

TOKENS_EXTRA = ["'s", '|', '--', "''", "``", "-", ".-", ".", ",", ";", ":",
                "¿", "?", "¡", "!", "(", ")", "...", '"', "1.", "2.", "3.", "4."]


def preprocesar(linea):
    stop_es = stopwords.words("spanish")
    tokens = word_tokenize(linea)
    tokens_limpios = [t.lower() for t in tokens
                      if t.lower() not in stop_es
                      and t not in string.punctuation
                      and t not in TOKENS_EXTRA]
    texto_limpio = " ".join(tokens_limpios)
    doc = nlp(texto_limpio)
    lemas = [token.lemma_ for token in doc
             if not token.is_space and len(token.lemma_) > 1]
    return " ".join(lemas)


def construir_corpus(lineas):
    return [preprocesar(linea) for linea in lineas]


def obtener_frecuencias(corpus, ngram_range, min_df=2):
    vectorizer = CountVectorizer(ngram_range=ngram_range, min_df=min_df)
    X = vectorizer.fit_transform(corpus)
    freq_df = pd.DataFrame(
        X.sum(axis=0).T,
        index=vectorizer.get_feature_names_out(),
        columns=['freq']
    ).sort_values(by='freq', ascending=False)
    return freq_df, vectorizer, X


def graficar_comparacion(freq_bi, freq_tri, top_n=15):
    plot_bi  = freq_bi.head(top_n).sort_values(by='freq', ascending=True)
    plot_tri = freq_tri.head(top_n).sort_values(by='freq', ascending=True)

    fig1, ax1 = plt.subplots(figsize=(10, 7))
    plot_bi.plot(kind='barh', ax=ax1, color='steelblue', legend=False)
    ax1.set_title(f'Top {top_n} Bigramas más frecuentes – Corpus Educación Colombia')
    ax1.set_xlabel('Frecuencia')
    ax1.set_ylabel('Bigrama')
    fig1.tight_layout()
    fig1.savefig("ngramas_bigramas.png", dpi=150)

    fig2, ax2 = plt.subplots(figsize=(10, 7))
    plot_tri.plot(kind='barh', ax=ax2, color='darkorange', legend=False)
    ax2.set_title(f'Top {top_n} Trigramas más frecuentes – Corpus Educación Colombia')
    ax2.set_xlabel('Frecuencia')
    ax2.set_ylabel('Trigrama')
    fig2.tight_layout()
    fig2.savefig("ngramas_trigramas.png", dpi=150)

    plt.show()


def predecir_siguiente(secuencia, vectorizer, X, top_k=5):
    secuencia = secuencia.lower().strip()
    nombres = vectorizer.get_feature_names_out()
    freqs   = X.sum(axis=0).A1
    candidatos = [(n, f) for n, f in zip(nombres, freqs)
                  if n.startswith(secuencia + " ")]
    if not candidatos:
        print(f"\nNo se encontraron continuaciones para: '{secuencia}'")
        return
    candidatos.sort(key=lambda x: x[1], reverse=True)
    print(f"\nContinuaciones más probables para '{secuencia}':")
    for ngrama, freq in candidatos[:top_k]:
        siguiente = ngrama[len(secuencia):].strip()
        print(f"  '{siguiente}'  (freq={int(freq)})")


corpus = construir_corpus(LINEAS)

print("CORPUS PROCESADO (con lematización)")
for i, doc in enumerate(corpus, 1):
    print(f"[{i}] {doc[:120]}...")

freq_bi,  vec_bi,  X_bi  = obtener_frecuencias(corpus, ngram_range=(2, 2))
freq_tri, vec_tri, X_tri = obtener_frecuencias(corpus, ngram_range=(3, 3))

print("\nTOP BIGRAMAS")
print(freq_bi.head(20))

print("\nTOP TRIGRAMAS")
print(freq_tri.head(20))

graficar_comparacion(freq_bi, freq_tri, top_n=15)

for semilla in ["educación calidad", "educación"]:
    predecir_siguiente(semilla, vec_bi, X_bi)
